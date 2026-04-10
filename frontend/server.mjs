import express from 'express'
import { createProxyMiddleware } from 'http-proxy-middleware'
import path from 'path'
import { fileURLToPath } from 'url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const app = express()
const port = Number(process.env.PORT || 80)
const backendTarget = process.env.BACKEND_URL || 'http://backend:8000'
const apiProxy = createProxyMiddleware({
  target: backendTarget,
  changeOrigin: true,
  secure: false,
})

app.use((req, res, next) => {
  if (req.url.startsWith('/api/')) {
    return apiProxy(req, res, next)
  }

  return next()
})

app.use(express.static(path.join(__dirname, 'dist')))

app.get('*', (_req, res) => {
  res.sendFile(path.join(__dirname, 'dist', 'index.html'))
})

app.listen(port, '0.0.0.0', () => {
  console.log(`Frontend server listening on port ${port}`)
  console.log(`Proxying /api to ${backendTarget}`)
})