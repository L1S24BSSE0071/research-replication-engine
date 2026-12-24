import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// The app talks to the FastAPI backend via VITE_API_BASE (see src/api.js).
// The /api proxy below is a convenience for local development only.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
});
