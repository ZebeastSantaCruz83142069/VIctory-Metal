#!/bin/sh
# Prints FGSynth (fg-api.sh): the generated frames. STUB until the synth part lands.
cat <<'OBJC'
@implementation FGSynth
- (nullable instancetype)initWithDevice:(id<MTLDevice>)device
                                  width:(NSUInteger)w
                                 height:(NSUInteger)h
                               settings:(const FGSettings *)s
{
    (void)device; (void)w; (void)h; (void)s;
    return nil;
}

- (BOOL)encodePairTo:(id<MTLCommandBuffer>)cb prev:(id<MTLTexture>)prev curr:(id<MTLTexture>)curr flow:(FGFlow *)flow
{
    (void)cb; (void)prev; (void)curr; (void)flow;
    return NO;
}

- (BOOL)encodeFrameTo:(id<MTLCommandBuffer>)cb t:(float)t output:(id<MTLTexture>)output
{
    (void)cb; (void)t; (void)output;
    return NO;
}
@end
OBJC
