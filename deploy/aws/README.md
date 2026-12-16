# AWS deployment (documented, not deployed)

> **Status:** this Terraform has been checked with `terraform fmt -check` and
> `terraform validate` (Terraform 1.9, AWS provider 5.x). It has **never been applied**:
> no AWS account was used for this project and nothing here has been run against AWS.
> Treat it as a reviewed design, not a tested deployment. Applying it creates billable
> resources.

## Architecture

```
            HTTPS (443, ACM cert)          :8000
 client ───────────────► ALB ───────────────────► ECS Fargate task (the Docker image)
          (80 → 301 to 443)                          │   │
                                                     │   └──► LLM API (Anthropic / OpenAI)
                                                     ▼
                                        RDS PostgreSQL 16 + pgvector
                                        (private, only reachable from the task SG)

 Secrets Manager ──(injected as env vars by ECS)──► DOCAGENT_DATABASE_URL,
                                                    DOCAGENT_API_KEY, LLM API key
 CloudWatch Logs ◄── container stdout
 ECR ──► image (scan on push, immutable tags)
```

| File | What it creates |
|---|---|
| `network.tf` | Security groups: ALB (443/80 from `allowed_cidr`), app (8000 from ALB only), DB (5432 from app only). Uses the default VPC. |
| `database.tf` | RDS PostgreSQL 16, encrypted, not publicly accessible, 7-day backups. |
| `secrets.tf` | Secrets for the database URL, a generated API key, and an (empty) LLM API key. |
| `ecs.tf` | ECR repo, ECS cluster, task definition, service, ALB, HTTPS listener, HTTP→HTTPS redirect, log group, IAM execution role limited to reading these three secrets. |

## Steps (if you choose to deploy)

```bash
cd deploy/aws/terraform
cp example.tfvars my.tfvars        # set region, allowed_cidr, certificate_arn
terraform init
terraform plan -var-file=my.tfvars # review every resource before applying
terraform apply -var-file=my.tfvars

# LLM key: set out of band so it never lands in Terraform state
aws secretsmanager put-secret-value --secret-id docagent/llm-api-key --secret-string "$ANTHROPIC_API_KEY"

# Build for x86_64 (Fargate default here) and push
REPO=$(terraform output -raw ecr_repository_url)
aws ecr get-login-password | docker login --username AWS --password-stdin "${REPO%/*}"
docker build --platform linux/amd64 -t "$REPO:v0.1.0" ../../..
docker push "$REPO:v0.1.0"
terraform apply -var-file=my.tfvars -var image_tag=v0.1.0

# Call it
KEY=$(aws secretsmanager get-secret-value --secret-id docagent/api-key --query SecretString --output text)
curl -H "X-API-Key: $KEY" https://<your-domain>/documents

# Tear down when done
terraform destroy -var-file=my.tfvars
```

## Deliberate simplifications (and what production would change)

- **Default VPC, public subnets for tasks** (public IP, but the security group only admits the
  ALB). Avoids a NAT gateway. Production: private subnets with NAT or VPC endpoints for ECR,
  Secrets Manager and CloudWatch.
- **Local Terraform state.** Production: S3 backend with DynamoDB locking.
- **One task, no autoscaling.** Add `aws_appautoscaling_target` on CPU or request count.
- **The DB password is in Terraform state** (via `random_password`). Alternative: RDS
  `manage_master_user_password` and have the app assemble the URL from the managed secret.
- **Ingestion runs inside the API request.** OCR of a long scan can take a while; at scale this
  would move to a queue (SQS) + worker, with S3 for the original files.
- **No WAF / rate limiting.** The API key authenticates callers but does not limit them.
- **Ollama is not deployed.** In AWS, use a hosted LLM (or Amazon Bedrock, which the
  Strands part supports natively; the LangGraph part would need `langchain-aws` added).
- **CI does not deploy.** A deploy job would assume an IAM role via GitHub OIDC, push to ECR and
  update the ECS service; it is intentionally left out.
