# Stage 1: Build the Nuxt application
FROM node:20-alpine AS builder

WORKDIR /app

# Copy package management files
COPY package.json package-lock.json ./

# Install dependencies cleanly
RUN npm ci

# Copy application source files
COPY . .

# Build the production bundle
RUN npm run build

# Stage 2: Optimized production runner
FROM node:20-alpine AS runner

WORKDIR /app

# Copy only the compiled output directory from builder stage
COPY --from=builder /app/.output ./.output

# Configure production environment variables
ENV NODE_ENV=production
ENV HOST=0.0.0.0
ENV PORT=3000

# Expose port 3000 for the Nitro server
EXPOSE 3000

# Launch the compiled Nitro server
CMD ["node", ".output/server/index.mjs"]
