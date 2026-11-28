import os


FOLDERS = ["C:/Users/micro/git/SKIP-Java/src", "C:/Users/micro/git/SKIP-Java-database-core/src/main/java"]

def collect_code_from_folder(folder):
    print(f"Collecting code from folder: {folder}")
    for subdir, dirs, files in os.walk(folder):
        for file in files:
            if file.endswith(".java"):
                file_path = os.path.join(subdir, file)
                with open(file_path, 'r', encoding='utf-8') as f:
                    code = f.read()
                code = code.strip()
                package = subdir.replace(folder, '').replace('/', '.').replace('\\', '.').strip('.')
                clazz = file.replace(".java", "")
                print(f"Package: {package}\nClass: {clazz}\nCode:\n```\n{code}\n```\n")


if __name__ == "__main__":
    for folder in FOLDERS:
        collect_code_from_folder(folder)
    print("Code collection completed.")

