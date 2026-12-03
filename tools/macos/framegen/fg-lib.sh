#!/bin/sh
# Sourced by the frame generator's part scripts (tools/macos/framegen/fg-*.sh).
#
# fg_msl NAME: reads Metal Shading Language from stdin and prints it as an
# Objective-C string constant, `static NSString *const NAME = @ "line\n" ...;`,
# so a part keeps its kernels readable in a heredoc and compiles them at run
# time with newLibraryWithSource, as the bridge does with its own kernels.
fg_msl() {
    printf 'static NSString *const %s = @\n' "$1"
    sed -e 's/\\/\\\\/g' -e 's/"/\\"/g' -e 's/^/    "/' -e 's/$/\\n"/'
    printf '    "";\n'
}
