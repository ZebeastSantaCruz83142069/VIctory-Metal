#!/bin/sh
# Prints FGFlow (fg-api.sh): motion between two frames. STUB until the flow part lands.
cat <<'OBJC'
@implementation FGFlow
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  width:(NSUInteger)w
                                 height:(NSUInteger)h
                               settings:(const FGSettings *)s
{
    (void)device; (void)w; (void)h; (void)s;
    return nil;
}

- (BOOL)encodeTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr
{
    (void)cb; (void)prev; (void)curr;
    return NO;
}
@end
OBJC
