using System.Globalization;

namespace DirectLLM.Hosting.Chat.Tools;

/// <summary>Evaluates an arithmetic expression with a small recursive-descent parser (no eval, no scripting engine):
/// numbers, <c>+ - * / % ^</c> (or <c>**</c>), parentheses, the constants <c>pi</c> and <c>e</c>, and the functions
/// sqrt, abs, exp, ln, log (base 10), log2, sin, cos, tan, asin, acos, atan, floor, ceil, round, min, max and pow.
/// Errors are <see cref="FormatException"/>s whose message says what is wrong.</summary>
public static class Calculator
{
    /// <summary>The longest expression it reads.</summary>
    public const int MaxLength = 1000;

    public static double Evaluate(string expression)
    {
        if (expression.Length > MaxLength)
        {
            throw new FormatException($"The expression is longer than {MaxLength} characters");
        }
        var p = new Parser(expression);
        double value = p.Expression();
        p.SkipSpace();
        if (!p.AtEnd)
        {
            throw new FormatException($"Unexpected '{p.Current}' at position {p.Position + 1}");
        }
        return value;
    }

    /// <summary>The value as the tool returns it: up to 15 significant digits, invariant culture.</summary>
    public static string Format(double value) =>
        double.IsNaN(value) ? "NaN (not a number)"
        : double.IsInfinity(value) ? (value > 0 ? "Infinity" : "-Infinity")
        : value.ToString("G15", CultureInfo.InvariantCulture);

    private sealed class Parser(string s)
    {
        private int _i;
        private int _depth;

        public int Position => _i;
        public bool AtEnd => _i >= s.Length;
        public char Current => s[_i];

        public void SkipSpace()
        {
            while (_i < s.Length && char.IsWhiteSpace(s[_i]))
            {
                _i++;
            }
        }

        private bool Accept(char c)
        {
            SkipSpace();
            if (_i < s.Length && s[_i] == c)
            {
                _i++;
                return true;
            }
            return false;
        }

        // expression := term (('+' | '-') term)*
        public double Expression()
        {
            if (++_depth > 100)
            {
                throw new FormatException("The expression is nested too deeply");
            }
            double v = Term();
            while (true)
            {
                if (Accept('+'))
                {
                    v += Term();
                }
                else if (Accept('-'))
                {
                    v -= Term();
                }
                else
                {
                    _depth--;
                    return v;
                }
            }
        }

        // term := unary (('*' | '/' | '%') unary)*
        private double Term()
        {
            double v = Unary();
            while (true)
            {
                SkipSpace();
                if (_i + 1 < s.Length && s[_i] == '*' && s[_i + 1] == '*')
                {
                    return v;
                }
                if (Accept('*'))
                {
                    v *= Unary();
                }
                else if (Accept('/'))
                {
                    double d = Unary();
                    if (d == 0)
                    {
                        throw new FormatException("Division by zero");
                    }
                    v /= d;
                }
                else if (Accept('%'))
                {
                    double d = Unary();
                    if (d == 0)
                    {
                        throw new FormatException("Division by zero");
                    }
                    v %= d;
                }
                else
                {
                    return v;
                }
            }
        }

        // unary := ('+' | '-') unary | power
        private double Unary()
        {
            if (Accept('-'))
            {
                return -Unary();
            }
            if (Accept('+'))
            {
                return Unary();
            }
            return Power();
        }

        // power := primary (('^' | '**') unary)?   (right-associative; -2^2 is -4)
        private double Power()
        {
            double b = Primary();
            SkipSpace();
            if (Accept('^'))
            {
                return Math.Pow(b, Unary());
            }
            if (_i + 1 < s.Length && s[_i] == '*' && s[_i + 1] == '*')
            {
                _i += 2;
                return Math.Pow(b, Unary());
            }
            return b;
        }

        private double Primary()
        {
            SkipSpace();
            if (AtEnd)
            {
                throw new FormatException("The expression ends too early");
            }
            if (Accept('('))
            {
                double v = Expression();
                if (!Accept(')'))
                {
                    throw new FormatException("Missing ')'");
                }
                return v;
            }
            char c = s[_i];
            if (char.IsAsciiDigit(c) || c == '.')
            {
                return Number();
            }
            if (char.IsAsciiLetter(c))
            {
                int start = _i;
                while (_i < s.Length && (char.IsAsciiLetterOrDigit(s[_i]) || s[_i] == '_'))
                {
                    _i++;
                }
                string name = s[start.._i].ToLowerInvariant();
                SkipSpace();
                if (_i < s.Length && s[_i] == '(')
                {
                    _i++;
                    var args = new List<double>();
                    if (!Accept(')'))
                    {
                        do
                        {
                            args.Add(Expression());
                        }
                        while (Accept(','));
                        if (!Accept(')'))
                        {
                            throw new FormatException($"Missing ')' after the arguments of {name}");
                        }
                    }
                    return Call(name, args);
                }
                return name switch
                {
                    "pi" => Math.PI,
                    "e" => Math.E,
                    "tau" => Math.Tau,
                    _ => throw new FormatException($"Unknown name '{name}'"),
                };
            }
            throw new FormatException($"Unexpected '{c}' at position {_i + 1}");
        }

        private double Number()
        {
            int start = _i;
            // Digits, a decimal point and '_' between digit groups (a comma separates function arguments).
            while (_i < s.Length && (char.IsAsciiDigit(s[_i]) || s[_i] is '.' or '_'))
            {
                _i++;
            }
            if (_i < s.Length && s[_i] is 'e' or 'E' && _i + 1 < s.Length &&
                (char.IsAsciiDigit(s[_i + 1]) || (s[_i + 1] is '+' or '-' && _i + 2 < s.Length && char.IsAsciiDigit(s[_i + 2]))))
            {
                _i += 2;
                while (_i < s.Length && char.IsAsciiDigit(s[_i]))
                {
                    _i++;
                }
            }
            string text = s[start.._i].Replace("_", "");
            if (!double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double v))
            {
                throw new FormatException($"'{s[start.._i]}' is not a number");
            }
            return v;
        }

        private static double Call(string name, List<double> a)
        {
            void Arity(int n)
            {
                if (a.Count != n)
                {
                    throw new FormatException($"{name} takes {n} argument{(n == 1 ? "" : "s")}");
                }
            }
            switch (name)
            {
                case "min" or "max":
                    if (a.Count == 0)
                    {
                        throw new FormatException($"{name} takes at least one argument");
                    }
                    return name == "min" ? a.Min() : a.Max();
                case "pow":
                    Arity(2);
                    return Math.Pow(a[0], a[1]);
                case "round" when a.Count == 2:
                    return Math.Round(a[0], (int)Math.Clamp(a[1], 0, 15), MidpointRounding.AwayFromZero);
            }
            Arity(1);
            double x = a[0];
            return name switch
            {
                "sqrt" => x < 0 ? throw new FormatException("sqrt of a negative number") : Math.Sqrt(x),
                "abs" => Math.Abs(x),
                "exp" => Math.Exp(x),
                "ln" => Math.Log(x),
                "log" or "log10" => Math.Log10(x),
                "log2" => Math.Log2(x),
                "sin" => Math.Sin(x),
                "cos" => Math.Cos(x),
                "tan" => Math.Tan(x),
                "asin" => Math.Asin(x),
                "acos" => Math.Acos(x),
                "atan" => Math.Atan(x),
                "floor" => Math.Floor(x),
                "ceil" => Math.Ceiling(x),
                "round" => Math.Round(x, MidpointRounding.AwayFromZero),
                _ => throw new FormatException($"Unknown function '{name}'"),
            };
        }
    }
}
