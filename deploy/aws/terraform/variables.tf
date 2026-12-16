variable "region" {
  type    = string
  default = "us-east-1"
}

variable "project" {
  type    = string
  default = "docagent"
}

variable "image_tag" {
  description = "Tag of the image pushed to the ECR repository created by this stack."
  type        = string
  default     = "latest"
}

variable "llm_provider" {
  description = "offline | openai | anthropic (ollama is for local use only)."
  type        = string
  default     = "anthropic"
}

variable "llm_model" {
  type    = string
  default = ""
}

variable "db_instance_class" {
  type    = string
  default = "db.t4g.micro"
}

variable "task_cpu" {
  type    = number
  default = 1024
}

variable "task_memory" {
  description = "MiB. The embedding model and OCR need more than the 512 MiB minimum."
  type        = number
  default     = 2048
}

variable "allowed_cidr" {
  description = "CIDR range allowed to reach the load balancer, e.g. your office or VPN range. No default on purpose."
  type        = string
  validation {
    condition     = can(cidrhost(var.allowed_cidr, 0))
    error_message = "allowed_cidr must be a valid CIDR block."
  }
}

variable "certificate_arn" {
  description = "ACM certificate ARN for the HTTPS listener (the API key travels in a header, so TLS is required)."
  type        = string
}
