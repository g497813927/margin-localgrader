FROM node:26-bookworm-slim
WORKDIR /opt/margin
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund && npm cache clean --force
COPY eslint.config.mjs ./
ENV PATH="/opt/margin/node_modules/.bin:${PATH}"
