const nativeFetch = window.fetch.bind(window);

const defaultBaseUrl = window.location.protocol.startsWith('http')
    ? window.location.origin
    : 'http://127.0.0.1:8000';
export const baseUrl = localStorage.getItem('pearApiBaseUrl') || defaultBaseUrl;

export function authHeaders(headers = {}) {
    const result = new Headers(headers);
    const token = localStorage.getItem('pearApiToken');
    if (token) result.set('X-API-Key', token);
    return result;
}

export async function secureFetch(input, options = {}) {
    const requestOptions = { ...options, headers: authHeaders(options.headers) };
    return nativeFetch(input, requestOptions);
}

export async function request(url, options = {}) {
    const response = await secureFetch(url, options);
    if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`请求失败 (${response.status}): ${errorText}`);
    }
    const contentType = response.headers.get('content-type') || '';
    return contentType.includes('application/json') ? response.json() : response.text();
}

export function installSecureFetch() {
    window.fetch = secureFetch;
}
