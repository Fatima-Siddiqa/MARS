# Frontend image (Next.js). Owner of the frontend: Aneeqa; Dockerfile added for deployment (Mariam).
# NEXT_PUBLIC_* values are fixed at build time, so the API address is a build argument.
FROM node:20-alpine
WORKDIR /app
ENV NEXT_TELEMETRY_DISABLED=1

COPY package.json package-lock.json ./
RUN npm ci

COPY . .
ARG NEXT_PUBLIC_API_URL=http://localhost:8000
ARG NEXT_PUBLIC_USE_MOCK=false
ARG NEXT_PUBLIC_LLM_REPORTS=true
ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL NEXT_PUBLIC_USE_MOCK=$NEXT_PUBLIC_USE_MOCK     NEXT_PUBLIC_LLM_REPORTS=$NEXT_PUBLIC_LLM_REPORTS
RUN npm run build

ENV NODE_ENV=production
EXPOSE 3000
CMD ["npm", "start"]
