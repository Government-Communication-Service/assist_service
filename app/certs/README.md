# CA certificates

These are public CA certificates. The app uses them to check that it's talking to the real RDS, OpenSearch and AWS endpoints.

They are not secrets. Each file holds only `BEGIN CERTIFICATE` blocks, with no private keys. The same certificates are published by AWS and ship in operating system and browser trust stores.

They're committed so that the set of CAs the app trusts is fixed and reviewed in git, not downloaded at deploy time. This is common practice. AWS's RDS documentation has clients point `sslrootcert` at its bundle. Libraries in `uv.lock` do the same: `certifi` and `botocore` each ship a CA bundle.

## Files

- **`rds-global-bundle.crt`.** The Amazon RDS CA bundle for every region, from https://truststore.pki.rds.amazonaws.com/global/global-bundle.pem. It's used unless `POSTGRES_VERIFY_SSL=false`, and the app connects with `sslmode=verify-full`.
- **`amazon-trust-services.crt`.** Amazon Root CA 1 to 4 and Starfield Services Root Certificate Authority - G2, copied from certifi 2026.10.23. They're also published at https://www.amazontrust.com/repository/.
  - Every AWS service endpoint and OpenSearch domain certificate chains to one of these roots.
  - Used for OpenSearch unless `OPENSEARCH_VERIFY_CERTS=false`, and by boto3 unless `PIN_AMAZON_CA_BUNDLE=false`. With both on, no other public CA can issue a certificate the app accepts for AWS traffic. That covers a compromised CA such as eMudhra in 2026.

## Checking a file

```sh
grep -c "BEGIN CERTIFICATE" app/certs/*.crt   # number of certificates
grep -c "PRIVATE KEY" app/certs/*.crt         # must be 0
openssl crl2pkcs7 -nocrl -certfile app/certs/amazon-trust-services.crt | openssl pkcs7 -print_certs -noout
```

## Updating

The earliest expiry is 31 December 2037 for the Amazon roots and 18 May 2061 for the RDS bundle. Replace a file if AWS adds or rotates a CA: download it from the URL above, check it as shown, and commit it under the same name.

All three checks are on by default. docker-compose and CI turn off the Postgres and OpenSearch checks for their local services. If a check fails in an environment, set its variable (`POSTGRES_VERIFY_SSL`, `OPENSEARCH_VERIFY_CERTS` or `PIN_AMAZON_CA_BUNDLE`) to `false` there. That turns the check off without a deploy.

## Git

`.gitignore` ignores everything in this folder except `__init__.py`, this README and the two `.crt` files. A private key placed here by mistake stays out of git. To add a certificate, add its exact filename to `.gitignore` as well.
