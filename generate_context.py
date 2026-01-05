import os

# --- CONFIGURATION ---
# Folders to completely ignore
IGNORE_DIRS = {
    "node_modules",
    ".git",
    ".vscode",
    ".idea",
    "__pycache__",
    "venv",
    "env",
    "bin",
    "obj",
    "libs",
    "dist",
    "build",
    "cmake-build-debug",
}

# File extensions to ignore (Images, Executables, Models, Zips)
IGNORE_EXTS = {
    ".exe",
    ".dll",
    ".so",
    ".o",
    ".obj",  # Binaries
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".svg",  # Images
    ".zip",
    ".tar",
    ".gz",
    ".7z",  # Archives
    ".onnx",
    ".pt",
    ".pth",
    ".h5",
    ".tflite",  # AI Models (Too big!)
    ".pyc",
    ".pkl",  # Python Cache
    ".json",
    ".lock",  # Lock files (often huge)
}

# Maximum file size to include (in bytes). 100KB is plenty for source code.
MAX_FILE_SIZE = 100 * 1024  # 100 KB

OUTPUT_FILE = "full_project_context.txt"


def generate_context():
    total_files = 0
    skipped_files = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as outfile:

        outfile.write("### PROJECT STRUCTURE ###\n")
        for root, dirs, files in os.walk("."):
            # Aggressively filter directories
            dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]

            level = root.replace(os.getcwd(), "").count(os.sep)
            indent = " " * 4 * (level)
            outfile.write(f"{indent}{os.path.basename(root)}/\n")

            subindent = " " * 4 * (level + 1)
            for f in files:
                if not any(f.endswith(ext) for ext in IGNORE_EXTS):
                    outfile.write(f"{subindent}{f}\n")

        outfile.write("\n" + "=" * 60 + "\n\n")
        outfile.write("### FILE CONTENTS ###\n")

        for root, dirs, files in os.walk("."):
            dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]

            for file in files:
                path = os.path.join(root, file)

                # Check 1: Is it in the ignore list?
                if any(file.endswith(ext) for ext in IGNORE_EXTS):
                    continue

                # Check 2: Is it the output file or this script?
                if file == OUTPUT_FILE or file == "generate_context.py":
                    continue

                # Check 3: Is the file too big?
                try:
                    file_size = os.path.getsize(path)
                    if file_size > MAX_FILE_SIZE:
                        print(
                            f"⚠️ Skipping large file: {path} ({file_size/1024:.1f} KB)"
                        )
                        skipped_files += 1
                        continue
                except OSError:
                    continue

                # Write the file content
                outfile.write(f"\n\n{'='*20} START OF FILE: {path} {'='*20}\n")
                try:
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        outfile.write(f.read())
                    total_files += 1
                except Exception as e:
                    outfile.write(f"[Error reading file: {str(e)}]")
                outfile.write(f"\n{'='*20} END OF FILE: {path} {'='*20}\n")

    print(f"\n✅ Success! Context generated in '{OUTPUT_FILE}'")
    print(f"📄 Included: {total_files} files")
    print(f"🚫 Skipped: {skipped_files} large files")


if __name__ == "__main__":
    generate_context()
