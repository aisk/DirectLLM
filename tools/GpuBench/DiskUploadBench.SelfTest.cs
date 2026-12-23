using System.Text;

internal sealed unsafe partial class DiskUploadBench
{
    /// <summary>What can be checked without a GPU, with a scratch file of 16 MiB: the volume rules, the scratch folder's life,
    /// the readers and DirectStorage into system memory.</summary>
    private int SelfTest(DiskVolume v)
    {
        const long bytes = 16 * MiB;
        int failed = 0;
        void Test(string name, Func<string?> body)
        {
            string? result;
            try
            {
                _ct.ThrowIfCancellationRequested();
                result = body();
            }
            catch (Exception e) when (IsExpected(e))
            {
                (result, failed) = ($"FAILED: {e.GetType().Name}: {e.Message}", failed + 1);
            }
            Console.WriteLine($"{name}: {result ?? "right"}");
        }
        static void Require(bool ok, string what)
        {
            if (!ok)
            {
                throw new InvalidDataException(what);
            }
        }
        static bool Refuses(Action a)
        {
            try
            {
                a();
                return false;
            }
            catch (Exception e) when (e is ArgumentException or IOException)
            {
                return true;
            }
        }
        string folder = Path.Combine(v.Folder, "directllm-disk-upload"), marker = Path.Combine(folder, "directllm-disk-upload.marker"),
            data = Path.Combine(folder, "scratch.bin"), other = Path.Combine(folder, "other.txt");
        Console.WriteLine($"Self-test on {v.Letter} {v.Model} ({v.Bus}), {v.Folder}");
        try
        {
            Test("paths without a drive letter are refused", () =>
            {
                foreach (string p in (string[])[@"\\server\share\x", @"\\?\Volume{00000000-0000-0000-0000-000000000000}\x", @"\\.\PhysicalDrive9\x"])
                {
                    Require(Refuses(() => DiskVolume.CheckPath(p)), $"{p} was accepted");
                }
                return null;
            });
            Test("external disks are refused by their bus", () =>
            {
                foreach ((string bus, bool refused) in new[] { ("USB", true), ("SD", true), ("iSCSI", true), ("SATA", false), ("NVMe", false), ("RAID", false) })
                {
                    Require((v with { Bus = bus }).Refused is not null == refused, bus);
                }
                return null;
            });
            Test("wrong words are told apart", () =>
            {
                var unit = new DiskUnit([new DiskExtent(4128, 8000, 0)]);
                byte[] memory = new byte[8000];
                fixed (byte* p = memory)
                {
                    DiskPattern.Fill(p, 4128, 8000);
                    var words = (ulong*)p;
                    (words[1], words[2], words[3], words[4]) = (DiskMismatch.Sentinel, 0, DiskPattern.Word(80_000), 12345);
                    var found = new DiskMismatch();
                    found.Add(p, unit, 7, bytes);
                    Require(found is { Wrong: 4, Untouched: 1, Zero: 1, Elsewhere: 1, Other: 1, FirstUnit: 7 }, found.ToString());
                    Require(found.First(bytes).Any(w => w.Contains("belongs at 80000")), "the offset of a foreign word");
                }
                return null;
            });
            Test("leftovers", () =>
            {
                Require(!Directory.Exists(folder) || DiskScratch.Clean(v.Folder), $"{folder} exists and is not the spike's");
                Directory.CreateDirectory(folder);
                File.WriteAllText(other, "mine");
                Require(!DiskScratch.Clean(v.Folder) && File.Exists(other), "a folder without a marker was touched");
                File.WriteAllText(marker, "something else");
                File.WriteAllText(data, "x");
                Require(!DiskScratch.Clean(v.Folder) && File.Exists(data), "a folder with a foreign marker was touched");
                File.Delete(marker);
                using (var killed = new FileStream(marker, FileMode.CreateNew))
                {
                    killed.Write(Encoding.ASCII.GetBytes("DirectLLM GpuBench disk-upload scratch folder. Safe to delete."));
                }
                Require(DiskScratch.Clean(v.Folder) && !File.Exists(data) && !File.Exists(marker), "the files of a killed run stayed");
                Require(File.Exists(other), "a foreign file was deleted");
                Require(Refuses(() => new DiskScratch(v, bytes, _ct).Dispose()) && File.Exists(other), "a folder with a foreign file was used");
                File.Delete(other);
                Directory.Delete(folder);
                return null;
            });
            Test("a cancelled write leaves nothing", () =>
            {
                using var stop = new CancellationTokenSource();
                stop.Cancel();
                try
                {
                    new DiskScratch(v, bytes, stop.Token).Dispose();
                    return "FAILED: it was not cancelled";
                }
                catch (OperationCanceledException)
                {
                    Require(!Directory.Exists(folder), "the folder stayed");
                    return null;
                }
            });
            using (var scratch = new DiskScratch(v, bytes, _ct))
            {
                Test("a second run on the folder is refused", () =>
                {
                    Require(Refuses(() => new DiskScratch(v, bytes, _ct).Dispose()) && File.Exists(scratch.Path), "it was not");
                    return null;
                });
                Test("BypassIO", () => BypassIo.Query(scratch.Path));
                // Sizes that are no multiple of a sector.
                DiskShape experts = DiskShape.Experts(0, bytes, [131_104, 70_016, 200_008]), chunks = DiskShape.Chunks("3 MiB", 0, bytes, 3 << 20, 1);
                void Reader(string name, Func<IDiskReader> open)
                {
                    foreach (DiskShape shape in new[] { experts, chunks })
                    {
                        Test($"{name}, {shape.Name}", () =>
                        {
                            using IDiskReader reader = open();
                            using var memory = new RamSlots(reader.SlotBytes(shape.UnitBytes), 5);
                            DiskUnit[] units = shape.Take(3 * bytes, 3);
                            memory.Run(reader, units, 4, _ct);
                            Require(memory.Wrong(reader, units) == 0, "wrong bytes");
                            // The check itself: one flipped bit must show.
                            *(byte*)(memory[units.Length - 1] + reader.Parts(units[^1]).First().From + 9) ^= 1;
                            Require(memory.Wrong(reader, units) == 1, "a wrong byte was not seen");
                            return null;
                        });
                    }
                }
                Reader("bounce", () => new BounceReader(scratch.Path, 4));
                Reader("direct", () => new DirectReader(scratch.Path, 4, 1 << 20));
                Reader("direct, 64 KiB reads", () => new DirectReader(scratch.Path, 8, 64 << 10));
                Test("direct, faults", () =>
                {
                    using var reader = new DirectReader(scratch.Path, 4);
                    using var memory = new RamSlots(reader.SlotBytes(chunks.UnitBytes), 64);
                    return ReaderFaults(reader, chunks, memory, bytes);
                });
                string why = "--no-dstorage";
                if (_o.NoStorage || !DirectStorage.TryLoad(out why))
                {
                    Console.WriteLine($"DirectStorage: left out, {why}");
                }
                else
                {
                    using var session = new StorageSession(scratch.Path, null, 4);
                    foreach (DiskShape shape in new[] { experts, chunks })
                    {
                        Test($"dstorage into memory, {shape.Name}", () =>
                        {
                            using var path = session.Open(1 << 20);
                            using var memory = new RamSlots(shape.UnitBytes, 6);
                            DiskUnit[] units = shape.Take(3 * bytes, 3);
                            path.Run(units, null, 6, i => memory[i], _ct);
                            Require(memory.Wrong(null, units) == 0, "wrong bytes");
                            memory.Clear();
                            path.RunAtDepth(units, null, 3, i => memory[i], _ct);
                            Require(memory.Wrong(null, units) == 0, "wrong bytes at depth 3");
                            return null;
                        });
                    }
                    Test("dstorage, faults", () =>
                    {
                        using var path = session.Open();
                        using var memory = new RamSlots(chunks.UnitBytes, 2);
                        return StorageFaults(path.Queue, path.File, scratch.Path, chunks.Units[1], memory, 4);
                    });
                    Test("the staging size stays", () =>
                    {
                        bool refused = false;
                        try
                        {
                            DirectStorage.UseStaging(8 << 20);
                        }
                        catch (InvalidOperationException)
                        {
                            refused = true;
                        }
                        Require(refused, "a second size was taken");
                        // The session's queue lives: the runtime itself must refuse, even the same size.
                        Require(DirectStorage.SetStagingBufferSize(4 << 20) < 0, "the runtime changed the size under a queue");
                        return null;
                    });
                }
            }
            Test("the scratch folder is gone", () =>
            {
                Require(!Directory.Exists(folder), "it is not");
                return null;
            });
        }
        catch (Exception e) when (IsExpected(e) || e is OperationCanceledException)
        {
            Console.WriteLine($"FAILED: {e.Message}");
            failed++;
        }
        Console.WriteLine(failed == 0 ? "Self-test passed." : $"{failed} FAILURES.");
        return failed == 0 ? 0 : 1;
    }
}
