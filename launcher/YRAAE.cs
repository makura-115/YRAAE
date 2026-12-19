using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("YRAAE")]
[assembly: AssemblyDescription("YRAAE - YouTube Real-Time AI Audio Enhancer")]
[assembly: AssemblyProduct("YRAAE")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

internal static class Program
{
    [STAThread]
    private static int Main(string[] args)
    {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string pythonw = Path.Combine(baseDir, ".venv", "Scripts", "pythonw.exe");
        string script = Path.Combine(baseDir, "step3_gui.py");

        if (!File.Exists(pythonw) || !File.Exists(script))
        {
            MessageBox.Show(
                "YRAAE の実行環境が見つかりませんでした。先に setup.bat を実行してください。\n\n" +
                "Pythonw: " + pythonw + "\nScript: " + script,
                "YRAAE Launcher Error",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return 1;
        }

        var psi = new ProcessStartInfo();
        psi.FileName = pythonw;
        psi.WorkingDirectory = baseDir;
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;

        string extraArgs = "";
        if (args != null && args.Length > 0)
        {
            for (int i = 0; i < args.Length; i++)
            {
                extraArgs += " \"" + args[i].Replace("\"", "\\\"") + "\"";
            }
        }
        psi.Arguments = "\"" + script + "\"" + extraArgs;
        psi.EnvironmentVariables["PYTHONUTF8"] = "1";

        try
        {
            Process.Start(psi);
            return 0;
        }
        catch (Exception ex)
        {
            MessageBox.Show(
                "YRAAE の起動に失敗しました:\n" + ex.Message,
                "YRAAE Launcher Error",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return 1;
        }
    }
}
