from django.conf import settings

def clerk_settings(request):
    """
    Expose Clerk settings to templates
    """
    return {
        'CLERK_PUBLISHABLE_KEY': settings.CLERK_PUBLISHABLE_KEY
    }
