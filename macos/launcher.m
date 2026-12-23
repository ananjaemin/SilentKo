// Run Python in the app process so camera permission belongs to SilentKo.
#import <Foundation/Foundation.h>
extern int Py_BytesMain(int argc, char **argv);

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *root = NSBundle.mainBundle.bundlePath.stringByDeletingLastPathComponent;
        NSString *python = [root stringByAppendingPathComponent:@".venv/bin/python"];
        NSString *script = [root stringByAppendingPathComponent:@"studio.py"];
        setenv("__PYVENV_LAUNCHER__", python.fileSystemRepresentation, 1);
        unsetenv("PYTHONPATH");
        unsetenv("PYTHONHOME");
        char *args[] = {(char *)python.fileSystemRepresentation, "-s",
                        (char *)script.fileSystemRepresentation, "--smoke", NULL};
        return Py_BytesMain(argc == 2 && !strcmp(argv[1], "--smoke") ? 4 : 3, args);
    }
}
