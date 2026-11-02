# Vite dev server. Build context: repository root.
FROM node:22-alpine

WORKDIR /app
RUN chown node:node /app
USER node

COPY --chown=node:node frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY --chown=node:node frontend ./

EXPOSE 5173
CMD ["npm", "run", "dev"]
