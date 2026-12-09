using Vortice.Direct3D12;
using Vortice.DirectML;

namespace DirectLLM.Gpu;

/// <summary>A compiled DirectML operator or graph recorded into the device's command list next to custom
/// dispatches, with <c>bindingSets</c> independent binding tables so one list can record it several times with
/// different buffers (one table per call site, or one per weight copy). Inputs are bound at execution (nothing is
/// owned by DML), so every buffer stays ours. The temporary resource is shared by all sets (DML dispatches are
/// serialized by the UAV barriers the device inserts); the persistent resource is initialized once. With
/// <c>sharedTemporary</c> the caller provides the execution temporary (<see cref="BindTemporary"/>), so many
/// operators that never run concurrently can share one scratch buffer.</summary>
public sealed class DmlOperator : IDisposable
{
    private readonly GpuDevice _device;
    private readonly IDMLCompiledOperator _compiled;
    private readonly IDMLBindingTable[] _tables;
    private readonly bool _ownsTemporary;
    private GpuBufferRange _temporary;
    private readonly GpuBuffer? _persistent;
    private readonly uint _descriptorStart;
    private readonly uint _descriptorCount;
    private readonly int _inputCount;
    private ulong _recordEpoch;

    /// <summary>Take ownership of <paramref name="compiled"/> (an operator or a graph with
    /// <paramref name="inputCount"/> inputs) and initialize it (one submission).</summary>
    public DmlOperator(GpuDevice device, IDMLCompiledOperator compiled, int inputCount, int bindingSets = 1,
        bool sharedTemporary = false)
    {
        if (bindingSets < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(bindingSets));
        }
        _device = device;
        _compiled = compiled;
        _inputCount = inputCount;
        _ownsTemporary = !sharedTemporary;
        IDMLDevice1 dml = device.Dml;

        using IDMLOperatorInitializer initializer = dml.CreateOperatorInitializer(_compiled);
        BindingProperties initProps = initializer.GetBindingProperties();
        BindingProperties execProps = _compiled.GetBindingProperties();
        uint perSet = Math.Max(execProps.RequiredDescriptorCount, 1);
        uint total = Math.Max(perSet * (uint)bindingSets, Math.Max(initProps.RequiredDescriptorCount, 1));
        (uint start, CpuDescriptorHandle cpu, GpuDescriptorHandle gpu) = device.AllocateDmlDescriptors(total);
        _descriptorStart = start;
        _descriptorCount = total;
        DescriptorsPerSet = perSet;
        ExecutionTemporaryBytes = execProps.TemporaryResourceSize;
        PersistentBytes = execProps.PersistentResourceSize;

        ulong ownTemporary = _ownsTemporary
            ? Math.Max(initProps.TemporaryResourceSize, execProps.TemporaryResourceSize)
            : initProps.TemporaryResourceSize;
        GpuBuffer? temporary = ownTemporary > 0
            ? device.CreateBuffer(ownTemporary, GpuBufferKind.Device, "dml-temp")
            : null;
        TemporaryBytes = _ownsTemporary ? ownTemporary : 0;
        if (execProps.PersistentResourceSize > 0)
        {
            _persistent = device.CreateBuffer(execProps.PersistentResourceSize, GpuBufferKind.Device,
                "dml-persistent");
        }

        // Initialize (on an isolated list, so whatever the caller has recorded stays unsubmitted).
        using (IDMLBindingTable init = dml.CreateBindingTable(new BindingTableDescription
        {
            Dispatchable = initializer,
            CPUDescriptorHandle = cpu,
            GPUDescriptorHandle = gpu,
            SizeInDescriptors = total,
        }))
        {
            if (_persistent is not null)
            {
                init.BindOutputs(new BufferBinding
                {
                    Buffer = _persistent.Resource, Offset = 0, SizeInBytes = execProps.PersistentResourceSize,
                });
            }
            if (initProps.TemporaryResourceSize > 0)
            {
                init.BindTemporaryResource(new BufferBinding
                {
                    Buffer = temporary!.Resource, Offset = 0, SizeInBytes = initProps.TemporaryResourceSize,
                });
            }
            device.Wait(device.ExecuteDmlIsolated(initializer, init, "DirectML initialize"));
        }

        _tables = new IDMLBindingTable[bindingSets];
        for (int s = 0; s < bindingSets; s++)
        {
            _tables[s] = dml.CreateBindingTable(new BindingTableDescription
            {
                Dispatchable = _compiled,
                CPUDescriptorHandle = new CpuDescriptorHandle(cpu, (int)(perSet * s), device.DmlDescriptorIncrement),
                GPUDescriptorHandle = new GpuDescriptorHandle(gpu, (int)(perSet * s), device.DmlDescriptorIncrement),
                SizeInDescriptors = perSet,
            });
            if (_persistent is not null)
            {
                _tables[s].BindPersistentResource(new BufferBinding
                {
                    Buffer = _persistent.Resource, Offset = 0, SizeInBytes = execProps.PersistentResourceSize,
                });
            }
        }
        if (_ownsTemporary)
        {
            if (temporary is not null)
            {
                BindTemporaryCore(temporary);
            }
        }
        else
        {
            temporary?.Dispose(); // the initializer's scratch only
        }
    }

    public int BindingSets => _tables.Length;
    public uint DescriptorsPerSet { get; }

    /// <summary>Bytes of the temporary this operator allocated itself (0 with a shared temporary).</summary>
    public ulong TemporaryBytes { get; }

    /// <summary>Bytes of temporary one execution needs.</summary>
    public ulong ExecutionTemporaryBytes { get; }

    public ulong PersistentBytes { get; }

    /// <summary>Bind a caller-owned execution temporary (at least <see cref="ExecutionTemporaryBytes"/>) to every
    /// binding set. Only for operators created with <c>sharedTemporary</c>.</summary>
    public void BindTemporary(GpuBufferRange temporary)
    {
        if (_ownsTemporary)
        {
            throw new InvalidOperationException("this DML operator owns its temporary");
        }
        temporary.Require(ExecutionTemporaryBytes, "DML temporary");
        BindTemporaryCore(temporary);
    }

    private void BindTemporaryCore(GpuBufferRange temporary)
    {
        _temporary = temporary;
        if (ExecutionTemporaryBytes == 0)
        {
            return;
        }
        foreach (IDMLBindingTable t in _tables)
        {
            t.BindTemporaryResource(new BufferBinding
            {
                Buffer = temporary.Buffer.Resource, Offset = temporary.Offset, SizeInBytes = ExecutionTemporaryBytes,
            });
        }
    }

    /// <summary>Bind <paramref name="inputs"/> (graph input order; an empty range = an optional input left
    /// unbound) and <paramref name="outputs"/> to binding set <paramref name="set"/>. Binding is separate from
    /// recording so a set bound once can be recorded many times (the descriptors stay valid).</summary>
    public void Bind(int set, ReadOnlySpan<GpuBufferRange> inputs, ReadOnlySpan<GpuBufferRange> outputs)
    {
        if (inputs.Length != _inputCount)
        {
            throw new ArgumentException($"DML operator takes {_inputCount} inputs, {inputs.Length} given");
        }
        var ins = new BindingDescription[inputs.Length];
        for (int i = 0; i < inputs.Length; i++)
        {
            ins[i] = inputs[i].IsEmpty ? default : Binding(inputs[i]);
        }
        var outs = new BindingDescription[outputs.Length];
        for (int i = 0; i < outputs.Length; i++)
        {
            outs[i] = outputs[i].IsEmpty ? default : Binding(outputs[i]);
        }
        _tables[set].BindInputs(ins);
        _tables[set].BindOutputs(outs);
    }

    private static BindingDescription Binding(GpuBufferRange r)
    {
        if ((r.Offset & 15) != 0)
        {
            throw new ArgumentException($"DML binding {r}: offset must be 16-byte aligned");
        }
        if (r.Buffer.Kind is not (GpuBufferKind.Device or GpuBufferKind.HostVisible))
        {
            throw new ArgumentException($"DML binding {r} must be a UAV-capable buffer");
        }
        return new BufferBinding { Buffer = r.Buffer.Resource, Offset = r.Offset, SizeInBytes = r.Length };
    }

    /// <summary>Record binding set <paramref name="set"/> into the open list. <paramref name="touched"/> are the
    /// buffers it reads or writes (for state transitions and barriers).</summary>
    public void Record(int set, ReadOnlySpan<GpuBufferRange> touched)
    {
        if (ExecutionTemporaryBytes > 0 && _temporary.IsEmpty)
        {
            throw new InvalidOperationException("DML operator: no temporary bound");
        }
        bool temp = ExecutionTemporaryBytes > 0;
        int extra = (temp ? 1 : 0) + (_persistent is null ? 0 : 1);
        GpuBufferRange[] all = new GpuBufferRange[touched.Length + extra];
        touched.CopyTo(all);
        int n = touched.Length;
        if (temp)
        {
            all[n++] = _temporary.Slice(0, ExecutionTemporaryBytes);
        }
        if (_persistent is not null)
        {
            all[n] = _persistent;
        }
        _device.RecordDml(_compiled, _tables[set], all);
        _recordEpoch = _device.OpenEpoch;
    }

    /// <summary>Releases the operator, its descriptors and buffers once the GPU no longer uses them.</summary>
    public void Dispose()
    {
        ulong fence = _recordEpoch == _device.OpenEpoch ? ulong.MaxValue : _device.LastSubmittedFence;
        _device.FreeDmlDescriptors(_descriptorStart, _descriptorCount, fence);
        foreach (IDMLBindingTable t in _tables)
        {
            _device.ReleaseLater(t, fence);
        }
        _device.ReleaseLater(_compiled, fence);
        if (_ownsTemporary && !_temporary.IsEmpty)
        {
            _temporary.Buffer.Dispose();
        }
        _persistent?.Dispose();
    }
}
