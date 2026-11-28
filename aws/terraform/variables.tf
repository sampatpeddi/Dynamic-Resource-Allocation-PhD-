variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "name" {
  description = "Prefix for all resources"
  type        = string
  default     = "dqp"
}

variable "instance_type" {
  description = "EC2 type for query workers (c5.xlarge = 4 vCPU)"
  type        = string
  default     = "c5.xlarge"
}

variable "vcpus" {
  description = "vCPUs of instance_type (must match the type)"
  type        = number
  default     = 4
}

variable "min_instances" {
  type    = number
  default = 1
}

variable "max_instances" {
  description = "HARD COST CAP. ASG can never exceed this."
  type        = number
  default     = 6
}

variable "dry_run" {
  description = "true = scaler Lambda only logs decisions, does not change the ASG"
  type        = bool
  default     = false
}

variable "use_spot" {
  description = "Run workers as Spot (cheaper, can be reclaimed; queue makes this safe)"
  type        = bool
  default     = false
}

variable "alarm_email" {
  description = "Optional email for the billing-style alarm when the ASG hits max_instances"
  type        = string
  default     = ""
}
