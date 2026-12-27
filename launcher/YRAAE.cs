using System;
using System.Collections.Generic;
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
    private static readonly HashSet<string> AllowedFlags = new HashSet<string>(StringComparer.Ordinal)
    {
        "--no-autostart",
    };

    private static string GetLogPath(string baseDir)
    {
        string localApp = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrEmpty(localApp))
        {
            return Path.Combine(localApp, "YRAAE", "logs", "yraae.log");
        }
        return Path.Combine(baseDir, "logs", "yraae.log");
    }

    [STAThread]
    private static int Main(string[] args)
    {
        string baseDir = AppDomain.CurrentDomain.BaseDirectory;
        string pythonw = Path.Combine(baseDir, ".venv", "Scripts", "pythonw.exe");
        string script = Path.Combine(baseDir, "step3_gui.py");
        string logPath = GetLogPath(baseDir);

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

        string extraArgs = "";
        if (args != null && args.Length > 0)
        {
            for (int i = 0; i < args.Length; i++)
            {
                string arg = args[i] ?? "";
                if (!AllowedFlags.Contains(arg))
                {
                    MessageBox.Show(
                        "未許可の起動引数が指定されました: " + arg + "\n\n" +
                        "使用可能な引数: --no-autostart",
                        "YRAAE Launcher Error",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 2;
                }
                extraArgs += " " + arg;
            }
        }

        var psi = new ProcessStartInfo();
        psi.FileName = pythonw;
        psi.WorkingDirectory = baseDir;
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;
        psi.Arguments = "\"" + script + "\"" + extraArgs;
        psi.EnvironmentVariables["PYTHONUTF8"] = "1";

        try
        {
            using (Process proc = Process.Start(psi))
            {
                if (proc == null)
                {
                    MessageBox.Show(
                        "YRAAE プロセスを開始できませんでした。\n\n診断ログ: " + logPath,
                        "YRAAE Launcher Error",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }

                // Detect immediate fatal crash (e.g. broken venv / missing DLL before Python excepthook)
                if (proc.WaitForExit(700) && proc.ExitCode != 0)
                {
                    int code = proc.ExitCode;
                    MessageBox.Show(
                        "YRAAE が起動直後に終了しました (終了コード: " + code + ")。\n" +
                        "仮想環境 (.venv) の破損や依存ライブラリの不足が考えられます。\n\n" +
                        "診断ログ:\n" + logPath + "\n\n" +
                        "解決しない場合は setup.bat を再実行してください。",
                        "YRAAE Launcher Error",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return code;
                }
            }
            return 0;
        }
        catch (Exception ex)
        {
            MessageBox.Show(
                "YRAAE の起動に失敗しました:\n" + ex.Message + "\n\n診断ログ:\n" + logPath,
                "YRAAE Launcher Error",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error
            );
            return 1;
        }
    }
}
