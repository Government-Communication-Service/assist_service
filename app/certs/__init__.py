"""Paths to the public CA certificates in this folder. See README.md for what they are and why they're committed."""

from pathlib import Path

_CERTS_DIR = Path(__file__).parent

# Amazon RDS root CAs for every region: https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem
RDS_CA_BUNDLE_PATH = _CERTS_DIR / "rds-global-bundle.crt"
# Amazon Trust Services roots: AWS service endpoints and OpenSearch domains.
AMAZON_TRUST_SERVICES_BUNDLE_PATH = _CERTS_DIR / "amazon-trust-services.crt"
