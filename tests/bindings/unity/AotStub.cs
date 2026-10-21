// The standalone binding test uses .NET; Unity supplies this attribute in players.
namespace AOT
{
    [System.AttributeUsage(System.AttributeTargets.Method)]
    internal sealed class MonoPInvokeCallbackAttribute : System.Attribute
    {
        public MonoPInvokeCallbackAttribute(System.Type callbackType) { }
    }
}
