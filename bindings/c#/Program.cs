using Examples;

try
{
    NNWExamples.Run(args.Length > 0 ? args[0] : "");
}
catch (Exception error)
{
    Console.Error.WriteLine($"Example failed: {error.Message}");
    Console.Error.WriteLine(error);
    Environment.ExitCode = 1;
}
