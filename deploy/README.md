# Развёртывание FitAgent

Сервис рассчитан на Ubuntu с Docker Compose v2 и системным Nginx.
База не публикует порты. Uvicorn обслуживает API и собранный веб-клиент
на 127.0.0.1:8000. Конфигурация Nginx и Android привязана к IP сервера.

## Настройка VPS

1. В каталоге /opt/fitagent (root, 0700) разместите compose.yaml и deploy/release
   (root, 0755), создайте index (0755) и .env (0600).
   Укажите OPENCODE_API_KEY и независимые POSTGRES_PASSWORD и JWT_SECRET.
   Для последних двух используйте отдельные результаты openssl rand -hex 48.
   Не меняйте пароль существующего тома только в файле окружения.
2. Соберите образ командой docker build -t fitagent:local-1 . в корне исходников.
   Из /opt/fitagent запустите ./deploy/release local-1 от root.
   Скрипт дождётся PostgreSQL, применит Alembic и проверит API и корень сайта.
3. После ручной индексации по инструкции README перенесите .fitagent/rag.sqlite3
   в /opt/fitagent/index/rag.sqlite3 (0644). Файл содержит только публичную справку.
   Проверяйте совпадение версии документов и индекса.
4. Для сертификата IP доступ к /.well-known/acme-challenge/ по HTTP должен
   вести в /var/www/html. Установите Certbot 5.4+ в /opt/fitagent-certbot и
   выполните после принятия условий Let's Encrypt:

```sh
/opt/fitagent-certbot/bin/certbot certonly --webroot -w /var/www/html \
  --preferred-profile shortlived --ip-address 109.120.178.182
```

5. Активируйте deploy/nginx.conf через sites-enabled, проверьте nginx -t и
   перезагрузите Nginx. Установите fitagent-renew.service и fitagent-renew.timer
   в /etc/systemd/system и включите systemctl enable --now fitagent-renew.timer.
   Проверка продления запускается каждые шесть часов. Контролируйте срок сертификата.

## Автодеплой

Системному пользователю deploy разрешён только запуск /opt/fitagent/deploy/release
без аргументов через sudo. Домашняя директория и .ssh принадлежат root.
На доверенном Mac с авторизованным GitHub CLI запустите bash deploy/configure-actions.sh.
Скрипт заменит ключ выделенного пользователя deploy, запишет пять GitHub Actions Secrets
и удалит локальную временную пару. Для записи нужны права администратора репозитория.
Не используйте ключ root для CI. Вход по SSH с ключом CI запускает принудительную команду.

После проверок master образ публикуется в GHCR. На сервер передаются digest образа,
имя пользователя и временный GITHUB_TOKEN через stdin. Конфигурация Docker для входа
удаляется после завершения. Сборка Android доступна в артефактах workflow.
Изменения системных файлов и compose.yaml устанавливаются на VPS отдельно.
При неудачной проверке нового контейнера восстанавливается предыдущий образ.
Схема PostgreSQL автоматически не откатывается. Используйте обратно совместимые
миграции и делайте резервные копии перед изменениями схемы.
Проверяйте место на диске и сохраняйте предыдущий образ для отката.
