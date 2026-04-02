// API utility functions
const API_BASE_URL = 'http://127.0.0.1:8000';

async function uploadImage(file) {
    const formData = new FormData();
    formData.append('image', file);
    
    const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        body: formData,
    });
    
    if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || 'Prediction failed from server');
    }
    
    return await response.json();
}
