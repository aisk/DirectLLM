using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Windows.Foundation;

namespace DirectLLM.App.Controls;

/// <summary>Lays its children out left to right and starts a new line where the next one does not fit, so a row of
/// buttons, cards or a settings line (label, box, hint) never runs past the window's edge. Each line is as tall as its
/// tallest child. A wrapping <see cref="TextBlock"/> (a hint) that does not fit the rest of a line wraps there when at
/// least <see cref="MinTextWidth"/> is left, instead of moving to a line of its own.</summary>
public sealed partial class WrapPanel : Panel
{
    public static readonly DependencyProperty HorizontalSpacingProperty = DependencyProperty.Register(
        nameof(HorizontalSpacing), typeof(double), typeof(WrapPanel), new PropertyMetadata(0.0, OnLayoutChanged));

    public static readonly DependencyProperty VerticalSpacingProperty = DependencyProperty.Register(
        nameof(VerticalSpacing), typeof(double), typeof(WrapPanel), new PropertyMetadata(0.0, OnLayoutChanged));

    public static readonly DependencyProperty MinTextWidthProperty = DependencyProperty.Register(
        nameof(MinTextWidth), typeof(double), typeof(WrapPanel), new PropertyMetadata(160.0, OnLayoutChanged));

    public double HorizontalSpacing
    {
        get => (double)GetValue(HorizontalSpacingProperty);
        set => SetValue(HorizontalSpacingProperty, value);
    }

    public double VerticalSpacing
    {
        get => (double)GetValue(VerticalSpacingProperty);
        set => SetValue(VerticalSpacingProperty, value);
    }

    public double MinTextWidth
    {
        get => (double)GetValue(MinTextWidthProperty);
        set => SetValue(MinTextWidthProperty, value);
    }

    private static void OnLayoutChanged(DependencyObject d, DependencyPropertyChangedEventArgs e) => ((WrapPanel)d).InvalidateMeasure();

    // The slot of each child from the last measure, relative to the panel; the arrange pass places them there.
    private Rect[] _slots = [];

    protected override Size MeasureOverride(Size availableSize)
    {
        double width = availableSize.Width;
        _slots = new Rect[Children.Count];
        double x = 0, y = 0, lineHeight = 0, widest = 0;
        int lineStart = 0;
        for (int i = 0; i < Children.Count; i++)
        {
            UIElement child = Children[i];
            child.Measure(new Size(width, double.PositiveInfinity));
            Size size = child.DesiredSize;
            if (size.Width == 0 && size.Height == 0)
            {
                _slots[i] = new Rect(x, y, 0, 0); // collapsed: takes no spacing either
                continue;
            }
            double left = x == 0 ? 0 : x + HorizontalSpacing;
            if (x > 0 && left + size.Width > width)
            {
                double rest = width - left;
                if (child is TextBlock { TextWrapping: not TextWrapping.NoWrap } && rest >= MinTextWidth)
                {
                    child.Measure(new Size(rest, double.PositiveInfinity));
                    size = child.DesiredSize;
                }
                else
                {
                    EndLine(lineStart, i, lineHeight);
                    y += lineHeight + VerticalSpacing;
                    lineStart = i;
                    x = left = 0;
                    lineHeight = 0;
                }
            }
            _slots[i] = new Rect(left, y, size.Width, size.Height);
            x = left + size.Width;
            lineHeight = Math.Max(lineHeight, size.Height);
            widest = Math.Max(widest, x);
        }
        EndLine(lineStart, Children.Count, lineHeight);
        return new Size(double.IsInfinity(width) ? widest : Math.Min(widest, width), y + lineHeight);
    }

    // Every child of a line gets the line's height, so cards of one line are as tall as each other and texts center.
    private void EndLine(int from, int to, double height)
    {
        for (int i = from; i < to; i++)
        {
            if (_slots[i].Width > 0 || _slots[i].Height > 0)
            {
                _slots[i].Height = height;
            }
        }
    }

    protected override Size ArrangeOverride(Size finalSize)
    {
        for (int i = 0; i < Children.Count; i++)
        {
            Children[i].Arrange(i < _slots.Length ? _slots[i] : default);
        }
        return finalSize;
    }
}
