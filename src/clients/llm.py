from openai import OpenAI, AzureOpenAI
from src.settings import settings


def get_openai_client() -> OpenAI:
    """
    Build an OpenAI client for a local or hosted OpenAI endpoint.

    Returns:
        OpenAI: A client pointed at ``LLM_BASE_URL``.
    """
    return OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)


def get_azure_openai_client() -> AzureOpenAI:
    """
    Build an AzureOpenAI client for an Azure OpenAI endpoint.

    The deployment is baked into the request path, so Azure ignores the ``model``
    argument that the OpenAI SDK still requires on each call.

    Returns:
        AzureOpenAI: A client pointed at ``AZURE_OPENAI_DEPLOYMENT`` on
        ``AZURE_OPENAI_ENDPOINT``.
    """
    return AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        azure_deployment=settings.azure_openai_deployment,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )
