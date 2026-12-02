Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=370f6dcc1ae65bcd ===
Gold sentences and facts:
Sentence 0: The small intestine or small bowel is the part of the gastrointestinal tract between the stomach and the large intestine , and is where most of the end absorption of food takes place . The small intestine has three distinct regions -- the duodenum , jejunum , and ileum . The duodenum is the shortest part of the small intestine and is where preparation for absorption begins . It also receives bile and pancreatic juice through the pancreatic duct , controlled by the sphincter of Oddi . The primary function of the small intestine is the absorption of nutrients and minerals from food , using small finger - like protrusions called villi .
  Fact 0.0: The small intestine is also called the small bowel.
  Fact 0.1: The small intestine is the part of the gastrointestinal tract between the stomach and the large intestine.
  Fact 0.2: Most of the end absorption of food takes place in the small intestine.
  Fact 0.3: The small intestine has three distinct regions.
  Fact 0.4: The three regions of the small intestine are the duodenum, jejunum, and ileum.
  Fact 0.5: The duodenum is the shortest part of the small intestine.
  Fact 0.6: Preparation for absorption begins in the duodenum.
  Fact 0.7: The duodenum receives bile through the pancreatic duct.
  Fact 0.8: The duodenum receives pancreatic juice through the pancreatic duct.
  Fact 0.9: The flow of bile and pancreatic juice into the duodenum is controlled by the sphincter of Oddi.
  Fact 0.10: The primary function of the small intestine is the absorption of nutrients and minerals from food.
  Fact 0.11: The small intestine uses small finger-like protrusions called villi for absorption.

Retrieved items:
<item 1>
Most digestion occurs in the small intestine. Acidic chyme enters the duodenum through the pyloric sphincter, where bile and bicarbonate-rich pancreatic and
Brunner’s gland secretions neutralize it and create conditions for digestive enzymes. The cecum receives material from the ileum; the ileocecal valve slows its
passage into the colon. The large intestine reabsorbs water and minerals and hosts gut-flora fermentation. Waste becomes feces, moves by peristalsis
</item 1>

<item 2>
Small intestine
This is because the cellulose is made out of beta - glucose , making the inter-monosaccharidal bindings different from the ones present in starch , which
consists of alpha - glucose . Humans lack the enzyme for splitting the beta - glucose - bonds , something reserved for herbivores and bacteria from the large
intestine . Absorption ( edit ) Digested food is now able to pass into the blood vessels in the wall of the intestine through either diffusion or active
transport . The small intestine is the site where most of the nutrients from ingested food are absorbed . The inner wall , or mucosa , of the small intestine is
lined with simple columnar epithelial tissue . Structurally , the mucosa is covered in wrinkles or folds called plicae circulares , which are considered
permanent features in the wall of the organ . They are distinct from rugae which are considered non-permanent or temporary allowing for distention and
contraction . From the plicae circulares project microscopic finger - like pieces of tissue called villi ( Latin for `` shaggy hair '' ) . The individual
epithelial cells also have finger - like projections known as microvilli .
</item 2>

<item 3>
Human digestive system
Most of the digestion of food takes place in the small intestine . Water and some minerals are reabsorbed back into the blood in the colon of the large
intestine . The waste products of digestion ( feces ) are defecated from the anus via the rectum . Contents ( hide ) 1 Components 1.1 Mouth 1.1. 1 Salivary
glands 1.1. 1.1 Saliva 1.1. 2 Tongue 1.1. 2.1 Taste 1.1. 3 Teeth 1.1. 4 Epiglottis 1.2 Pharynx 1.3 Esophagus 1.4 Diaphragm 1.5 Stomach 1.6 Spleen 1.7 Liver 1.7.
1 Bile 1.7. 2 Gallbladder 1.8 Pancreas 1.9 Lower gastrointestinal tract 1.9. 1 Small intestine 1.9. 2 Cecum 1.9.
</item 3>

<item 4>
Human digestive system
Chyle is then transported through the lymphatic system to the rest of the body . The suspensory muscle marks the end of the duodenum and the division between
the upper gastrointestinal tract and the lower GI tract . The digestive tract continues as the jejunum which continues as the ileum . The jejunum , the
midsection of the small intestine contains circular folds , flaps of doubled mucosal membrane which partially encircle and sometimes completely encircle the
lumen of the intestine . These folds together with villi serve to increase the surface area of the jejunum enabling an increased absorption of digested sugars ,
amino acids and fatty acids into the bloodstream . The circular folds also slow the passage of food giving more time for nutrients to be absorbed . The last
part of the small intestine is the ileum . This also contains villi and vitamin B12 ; bile acids and any residue nutrients are absorbed here . When the chyme is
exhausted of its nutrients the remaining waste material changes into the semi-solids called feces , which pass to the large intestine , where bacteria in the
gut flora further break down residual proteins and starches .
</item 4>

<item 5>
Human digestive system
This breaks down fats to some degree though is not as efficient as the pancreatic lipase . The pylorus , the lowest section of the stomach which attaches to the
duodenum via the pyloric canal , contains countless glands which secrete digestive enzymes including gastrin . After an hour or two , a thick semi-liquid called
chyme is produced . When the pyloric sphincter , or valve opens , chyme enters the duodenum where it mixes further with digestive enzymes from the pancreas ,
and then passes through the small intestine , where digestion continues . When the chyme is fully digested , it is absorbed into the blood . 95 % of absorption
of nutrients occurs in the small intestine . Water and minerals are reabsorbed back into the blood in the colon of the large intestine , where the environment
is slightly acidic . Some vitamins , such as biotin and vitamin K produced by bacteria in the gut flora of the colon are also absorbed . The parietal cells in
the fundus of the stomach , produce a glycoprotein called intrinsic factor which is essential for the absorption of vitamin B12 .
</item 5>

<item 6>
Humans cannot digest cellulose because its β-glucose bonds differ from starch’s α-glucose bonds; digestion requires enzymes found in herbivores or some
large-intestine bacteria. The small intestine absorbs most nutrients into blood vessels by diffusion or active transport. Its simple columnar mucosa has
permanent folds (plicae circulares), covered with villi, whose epithelial cells bear microvilli. Rugae, unlike plicae, are temporary folds that allow distention
and contraction.
</item 6>

<item 7>
The stomach produces chyme, which passes through the pylorus into the duodenum for further digestion. About 95% of nutrient absorption occurs in the small
intestine; the colon reabsorbs water and minerals and absorbs some bacteria-produced vitamins. Vitamin B12 is protected in the stomach by haptocorrin, then
binds intrinsic factor and is absorbed in the ileum. The stomach can hold about one litre in adults. The spleen breaks down old blood cells; resulting bilirub
</item 7>

<item 8>
Small intestine
The three major classes of nutrients that undergo digestion are proteins , lipids ( fats ) and carbohydrates : Proteins are degraded into small peptides and
amino acids before absorption . Chemical breakdown begins in the stomach and continues in the small intestine . Proteolytic enzymes , including trypsin and
chymotrypsin , are secreted by the pancreas and cleave proteins into smaller peptides . Carboxypeptidase , which is a pancreatic brush border enzyme , splits
one amino acid at a time . Aminopeptidase and dipeptidase free the end amino acid products . Lipids ( fats ) are degraded into fatty acids and glycerol .
Pancreatic lipase breaks down triglycerides into free fatty acids and monoglycerides . Pancreatic lipase works with the help of the salts from the bile secreted
by the liver and stored in the gall bladder . Bile salts attach to triglycerides to help emulsify them , which aids access by pancreatic lipase .
</item 8>

<item 9>
Small intestine
The individual epithelial cells also have finger - like projections known as microvilli . The functions of the plicae circulares , the villi , and the
microvilli are to increase the amount of surface area available for the absorption of nutrients , and to limit the loss of said nutrients to intestinal fauna .
Each villus has a network of capillaries and fine lymphatic vessels called lacteals close to its surface . The epithelial cells of the villi transport nutrients
from the lumen of the intestine into these capillaries ( amino acids and carbohydrates ) and lacteals ( lipids ) . The absorbed substances are transported via
the blood vessels to different organs of the body where they are used to build complex substances such as the proteins required by our body . The material that
remains undigested and unabsorbed passes into the large intestine . Absorption of the majority of nutrients takes place in the jejunum , with the following
notable exceptions : Iron is absorbed in the duodenum . Vitamin B12 and bile salts are absorbed in the terminal ileum . Water is absorbed by osmosis and lipids
by passive diffusion throughout the small intestine .
</item 9>

<item 10>
Human digestive system
These are then absorbed by villi on the intestinal wall . If fats are not absorbed in this way in the small intestine problems can arise later in the large
intestine which is not equipped to absorb fats . Bile also helps in the absorption of vitamin K from the diet . Bile is collected and delivered through the
common hepatic duct . This duct joins with the cystic duct to connect in a common bile duct with the gallbladder . Bile is stored in the gallbladder for release
when food is discharged into the duodenum and also after a few hours . Gallbladder ( edit ) The gallbladder is a hollow part of the biliary tract that sits just
beneath the liver , with the gallbladder body resting in a small depression . It is a small organ where the bile produced by the liver is stored , before being
released into the small intestine . Bile flows from the liver through the bile ducts and into the gall bladder for storage . The bile is released in response to
cholecystokinin ( CCK ) a peptide hormone released from the duodenum .
</item 10>

<item 11>
In the duodenum, pancreatic lipase and colipase digest fats in chyme. Enterocytes, especially abundant in the small intestine, have villi and microvilli that
increase surface area for digestion and absorption. Chylomicrons pass into lymphatic capillaries called lacteals, where they mix with lymph to form milky chyle.
The lymphatic system transports chyle throughout the body.
</item 11>

<item 12>
Small intestine
Water is absorbed by osmosis and lipids by passive diffusion throughout the small intestine . Sodium bicarbonate is absorbed by active transport and glucose and
amino acid co-transport Fructose is absorbed by facilitated diffusion . Immunological ( edit ) The small intestine supports the body 's immune system . The
presence of gut flora appears to contribute positively to the host 's immune system . Peyer 's patches , located within the ileum of the small intestine , are
an important part of the digestive tract 's local immune system . They are part of the lymphatic system , and provide a site for antigens from potentially
harmful bacteria or other microorganisms in the digestive tract to be sampled , and subsequently presented to the immune system . Gene and protein expression (
edit ) Further information : Bioinformatics § Gene and protein expression About 20,000 protein coding genes are expressed in human cells and 70 % of these genes
are expressed in the normal duodenum . Some 300 of these genes are more specifically expressed in the duodenum with very few genes expressed only in the small
intestine .
</item 12>

<item 13>
Mucus lubricates the intestine, while small, digested food particles are absorbed through its wall into blood. Chyme enters the duodenal bulb, then passes
through the C-shaped duodenum, where most digestion occurs. Segmentation mixes and slowly moves chyme, allowing absorption. The jejunum’s circular folds and
villi increase surface area for nutrient uptake. The ileum absorbs vitamin B12, bile acids, and remaining nutrients; chyle travels through the lymphatic system.
Remaining
</item 13>

<item 14>
The small intestine absorbs water by osmosis, lipids by passive diffusion, sodium bicarbonate by active transport, glucose and amino acids by co-transport, and
fructose by facilitated diffusion. Gut flora and ileal Peyer’s patches support immune defense by sampling antigens. Around 70% of human protein-coding genes are
expressed in the duodenum; examples include FABP2, FABP6, and Paneth-cell DEFA6. Disorders include obstruction (ileus
</item 14>

<item 15>
Human digestive system
In the duodenum , pancreatic lipase is secreted together with a co-enzyme , colipase to further digest the fat content of the chyme . From this breakdown ,
smaller particles of emulsified fats called chylomicrons are produced . There are also digestive cells called enterocytes lining the intestines ( the majority
being in the small intestine ) . They are unusual cells in that they have villi on their surface which in turn have innumerable microvilli on their surface .
All these villi make for a greater surface area , not only for the absorption of chyme but also for its further digestion by large numbers of digestive enzymes
present on the microvilli . The chylomicrons are small enough to pass through the enterocyte villi and into their lymph capillaries called lacteals . A milky
fluid called chyle , consisting mainly of the emulsified fats of the chylomicrons , results from the absorbed mix with the lymph in the lacteals . Chyle is then
transported through the lymphatic system to the rest of the body .
</item 15>

<item 16>
The small intestine’s plicae circulares, villi, and epithelial microvilli increase absorptive surface area and reduce nutrient loss to intestinal fauna. Villi
contain capillaries and lymphatic lacteals: epithelial cells send amino acids and carbohydrates into blood capillaries and lipids into lacteals, which transport
them for use by the body. Most nutrients are absorbed in the jejunum; iron mainly in the duodenum, and vitamin B12 and bile salts
</item 16>

<item 17>
Human digestive system
The mucus component lubricates the walls of the intestine . When the digested food particles are reduced enough in size and composition , they can be absorbed
by the intestinal wall and carried to the bloodstream . The first receptacle for this chyme is the duodenal bulb . From here it passes into the first of the
three sections of the small intestine , the duodenum . ( The next section is the jejunum and the third is the ileum ) . The duodenum is the first and shortest
section of the small intestine . It is a hollow , jointed C - shaped tube connecting the stomach to the jejunum . It starts at the duodenal bulb and ends at the
suspensory muscle of duodenum . The attachment of the suspensory muscle to the diaphragm is thought to help the passage of food by making a wider angle at its
attachment . Most food digestion takes place in the small intestine . Segmentation contractions act to mix and move the chyme more slowly in the small intestine
allowing more time for absorption ( and these continue in the large intestine ) .
</item 17>

<item 18>
The human digestive system comprises the gastrointestinal tract and accessory organs: tongue, salivary glands, pancreas, liver, and gallbladder. Digestion
begins in the mouth, where chewing mixes food with saliva to form a swallowable bolus. Food travels through the esophagus and stomach, then is broken into
smaller components for absorption and assimilation. The tract includes the pharynx, esophagus, stomach, small intestine, colon, rectum, and anus. Imaging may
examine
</item 18>

<item 19>
The small intestine, between the stomach and large intestine, is the main site of nutrient and mineral absorption. Its three regions are the duodenum, jejunum,
and ileum. The duodenum begins digestion and receives bile and pancreatic juice through the pancreatic duct, regulated by the sphincter of Oddi. Villi increase
absorptive surface area. The ileum contains Peyer’s patches; the duodenum has Brunner’s glands. It develops from the embryonic midg
</item 19>

<item 20>
Human digestive system
The celiac artery supplies the liver , stomach , spleen and the upper 1 / 3 of the duodenum ( to the sphincter of Oddi ) and the pancreas with oxygenated blood
. Most of the blood is returned to the liver via the portal venous system for further processing and detoxification before returning to the systemic circulation
via the hepatic portal vein . The next branch from the abdominal aorta is the superior mesenteric artery , which supplies the regions of the digestive tract
derived from the midgut , which includes the distal 2 / 3 of the duodenum , jejunum , ileum , cecum , appendix , ascending colon , and the proximal 2 / 3 of the
transverse colon . The final branch which is important for the digestive system is the inferior mesenteric artery , which supplies the regions of the digestive
tract derived from the hindgut , which includes the distal 1 / 3 of the transverse colon , descending colon , sigmoid colon , rectum , and the anus above the
pectinate line . Nerve supply ( edit ) Dietary life rules , Japan , Edo period .
</item 20>
=== END ITEM id=370f6dcc1ae65bcd ===

=== ITEM id=79dde5e85a7c9a54 ===
Gold sentences and facts:
Sentence 0: The right-most label conveys the top - level domain ; for example , the domain name www.example.com belongs to the top - level domain com . The hierarchy of domains descends from the right to the left label in the name ; each label to the left specifies a subdivision , or subdomain of the domain to the right . For example : the label example specifies a node example.com as a subdomain of the com domain , and www is a label to create www.example.com , a subdomain of example.com . Each label may contain from 1 to 63 octets . The empty label is reserved for the root node and when fully qualified is expressed as the empty label terminated by a dot . The full domain name may not exceed a total length of 253 ASCII characters in its textual representation . Thus , when using a single character per label , the limit is 127 levels : 127 characters plus 126 dots have a total length of 253 . In practice , some domain registries may have shorter limits . A hostname is a domain name that has at least one associated IP address . For example , the domain names www.example.com and example.com are also hostnames , whereas the com domain is not . However , other top - level domains , particularly country code top - level domains , may indeed have an IP address , and if so , they are also hostnames . Hostnames impose restrictions on the characters allowed in the corresponding domain name . A valid hostname is also a valid domain name , but a valid domain name may not necessarily be valid as a hostname .
  Fact 0.0: The right-most label of a domain name conveys the top-level domain.
  Fact 0.1: In www.example.com, the top-level domain is com.
  Fact 0.2: The hierarchy of domains descends from the right label to the left label in the name.
  Fact 0.3: Each label to the left specifies a subdivision, or subdomain, of the domain to its right.
  Fact 0.4: The label example specifies the node example.com as a subdomain of the com domain.
  Fact 0.5: The label www creates www.example.com, a subdomain of example.com.
  Fact 0.6: Each label may contain from 1 to 63 octets.
  Fact 0.7: The empty label is reserved for the root node.
  Fact 0.8: When fully qualified, the root node is expressed as the empty label terminated by a dot.
  Fact 0.9: The full domain name may not exceed a total length of 253 ASCII characters in its textual representation.
  Fact 0.10: When using a single character per label, the limit is 127 levels.
  Fact 0.11: 127 characters plus 126 dots have a total length of 253.
  Fact 0.12: In practice, some domain registries may have shorter limits.
  Fact 0.13: A hostname is a domain name that has at least one associated IP address.
  Fact 0.14: The domain names www.example.com and example.com are also hostnames.
  Fact 0.15: The com domain is not a hostname.
  Fact 0.16: Other top-level domains, particularly country code top-level domains, may have an IP address.
  Fact 0.17: If another top-level domain has an IP address, it is also a hostname.
  Fact 0.18: Hostnames impose restrictions on the characters allowed in the corresponding domain name.
  Fact 0.19: A valid hostname is also a valid domain name.
  Fact 0.20: A valid domain name may not necessarily be valid as a hostname.

Retrieved items:
<item 1>
Domain name
Below these levels , the next domain name component has been used to designate a particular host server . Therefore , ftp.example.com might be an FTP server ,
www.example.com would be a World Wide Web server , and mail.example.com could be an email server , each intended to perform only the implied function . Modern
technology allows multiple physical servers with either different ( cf . load balancing ) or even identical addresses ( cf . anycast ) to serve a single
hostname or domain name , or multiple domain names to be served by a single computer . The latter is very popular in Web hosting service centers , where service
providers host the websites of many organizations on just a few servers . The hierarchical DNS labels or components of domain names are separated in a fully
qualified name by the full stop ( dot , . ) . Internationalized domain names Main article : Internationalized domain name The character set allowed in the
Domain Name System is based on ASCII and does not allow the representation of names and words of many languages in their native scripts or alphabets . ICANN
approved the Internationalized domain name ( IDNA ) system , which maps Unicode strings used in application user interfaces into the valid DNS character set by
an encoding called Punycode .
</item 1>

<item 2>
Domain name
Some examples of generic names are books.com , music.com , and travel.info . Companies have created brands based on generic names , and such generic domain
names may be valuable . Domain names are often simply referred to as domains and domain name registrants are frequently referred to as domain owners , although
domain name registration with a registrar does not confer any legal ownership of the domain name , only an exclusive right of use for a particular duration of
time . The use of domain names in commerce may subject them to trademark law . History The practice of using a simple memorable abstraction of a host 's
numerical address on a computer network dates back to the ARPANET era , before the advent of today 's commercial Internet . In the early network , each computer
on the network retrieved the hosts file ( host. txt ) from a computer at SRI ( now SRI International ) , which mapped computer host names to numerical addresses
. The rapid growth of the network made it impossible to maintain a centrally organized hostname registry and in 1983 the Domain Name System was introduced on
the ARPANET and published by the Internet Engineering Task Force as RFC 882 and RFC 883 .
</item 2>

<item 3>
Domain name
example TLD . Domain names used in works of fiction have often been registered in the DNS , either by their creators or by cybersquatters attempting to profit
from it . This phenomenon prompted NBC to purchase the domain name Hornymanatee.com after talk - show host Conan O'Brien spoke the name while ad - libbing on
his show . O'Brien subsequently created a website based on the concept and used it as a running gag on the show . See also Domain hack Domain hijacking Domain
name warehousing Domain registration Domain tasting Domain transfer Domaining Geodomain List of Internet top - level domains Reverse domain name hijacking
Reverse domain name notation References Jump up ^ ANI ( 2017 - 07 - 27 ) . `` Internet grows , 330.6 mil domain name registrations in Q1 : VeriSign '' .
Business Standard India . Retrieved 2017 - 07 - 28 . Jump up ^ `` RFC 4034 - Resource Records for the DNS Security Extensions '' . ietf.org . Jump up ^ RFC 3467
, Role of the Domain Name System ( DNS ) , J.C.
</item 3>

<item 4>
Domain name
For example : the label example specifies a node example.com as a subdomain of the com domain , and www is a label to create www.example.com , a subdomain of
example.com . Each label may contain from 1 to 63 octets . The empty label is reserved for the root node and when fully qualified is expressed as the empty
label terminated by a dot . The full domain name may not exceed a total length of 253 ASCII characters in its textual representation . Thus , when using a
single character per label , the limit is 127 levels : 127 characters plus 126 dots have a total length of 253 . In practice , some domain registries may have
shorter limits . A hostname is a domain name that has at least one associated IP address . For example , the domain names www.example.com and example.com are
also hostnames , whereas the com domain is not . However , other top - level domains , particularly country code top - level domains , may indeed have an IP
address , and if so , they are also hostnames . Hostnames impose restrictions on the characters allowed in the corresponding domain name .
</item 4>

<item 5>
Domain name
For special purposes , such as network testing , documentation , and other applications , IANA also reserves a set of special - use domain names . This list
contains domain names such as example , local , localhost , and test . Other top - level domain names containing trade marks are registered for corporate use .
Cases include brands such as BMW , Google , and Canon . Second - level and lower level domains Below the top - level domains in the domain name hierarchy are
the second - level domain ( SLD ) names . These are the names directly to the left of . com , . net , and the other top - level domains . As an example , in the
domain example.co.uk , co is the second - level domain . Next are third - level domains , which are written immediately to the left of a second - level domain .
There can be fourth - and fifth - level domains , and so on , with virtually no limitation . An example of an operational domain name with four levels of domain
labels is sos.state.oh.us . Each label is separated by a full stop ( dot ) . '
</item 5>

<item 6>
Domain name
The first - level set of domain names are the top - level domains ( TLDs ) , including the generic top - level domains ( gTLDs ) , such as the prominent domains
com , info , net , edu , and org , and the country code top - level domains ( ccTLDs ) . Below these top - level domains in the DNS hierarchy are the second -
level and third - level domain names that are typically open for reservation by end - users who wish to connect local area networks to the Internet , create
other publicly accessible Internet resources or run web sites . The registration of these domain names is usually administered by domain name registrars who
sell their services to the public . A fully qualified domain name ( FQDN ) is a domain name that is completely specified with all labels in the hierarchy of the
DNS , having no parts omitted . Labels in the Domain Name System are case - insensitive , and may therefore be written in any desired capitalization method ,
but most commonly domain names are written in lowercase in technical contexts .
</item 6>

<item 7>
Domain name
Each label is separated by a full stop ( dot ) . ' sos ' is said to be a sub-domain of ' state.oh.us ' , and ' state ' a sub-domain of ' oh.us ' , etc . In
general , subdomains are domains subordinate to their parent domain . An example of very deep levels of subdomain ordering are the IPv6 reverse resolution DNS
zones , e.g. , 1.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.ip6.arpa , which is the reverse DNS resolution domain name for the IP address of
a loopback interface , or the localhost name . Second - level ( or lower - level , depending on the established parent hierarchy ) domain names are often
created based on the name of a company ( e.g. , bbc.co.uk ) , product or service ( e.g. hotmail.com ) . Below these levels , the next domain name component has
been used to designate a particular host server .
</item 7>

<item 8>
Domain name
Jump up ^ `` About the Program - ICANN New gTLDs '' . Jump up ^ `` IANA -- Root Zone Database '' . iana.org . Jump up ^ Cheshire , S. , Krochmal M. `` RFC6761 -
Special - Use Domain Names '' . Internet Engineering Task Force ( IETF ) . Retrieved 3 May 2015 . Jump up ^ `` Executive Summary - dot brand observatory '' .
Jump up ^ Internet Grows to 294 Million Domain Names in the First Quarter of 2015 , Jun 30 , 2015 . Jump up ^ `` Thirty years of . COM domains - and the numbers
are up '' . Geekzone . Mar 13 , 2015 . Retrieved Mar 25 , 2016 . Jump up ^ Evangelista , Benny. 2010 . `` 25 years of . com names . '' San Francisco Chronicle .
March 15 , p. 1 Jump up ^ `` Domain domination : The com TLD larger than all ccTLDs combined '' . Royal.pingdom.com . Retrieved 2012 - 07 - 25 .
</item 8>

<item 9>
Domain name
Contents ( hide ) 1 Purpose 2 History 3 Domain name space 3.1 Domain name syntax 3.2 Top - level domains 3.3 Second - level and lower level domains 3.4
Internationalized domain names 4 Domain name registration 4.1 History 4.2 Administration 4.3 Technical requirements and process 4.4 Business models 5 Resale of
domain names 6 Domain name confusion 7 Use in web site hosting 8 Abuse and regulation 8.1 Truth in Domain Names Act 8.2 Seizures 8.3 Suspensions 9 Fictitious
domain name 10 See also 11 References 12 External links Purpose Domain names serve to identify Internet resources , such as computers , networks , and services
, with a text - based label that is easier to memorize than the numerical addresses used in the Internet protocols . A domain name may represent entire
collections of such resources or individual instances . Individual Internet host computers use domain names as host identifiers , also called host names . The
term host name is also used for the leaf labels in the domain name system , usually without further subordinate domain name space .
</item 9>

<item 10>
Domain name
More correctly , authorized users are known as `` registrants '' or as `` domain holders '' . ICANN publishes the complete list of TLD registries and domain
name registrars . Registrant information associated with domain names is maintained in an online database accessible with the WHOIS protocol . For most of the
250 country code top - level domains ( ccTLDs ) , the domain registries maintain the WHOIS ( Registrant , name servers , expiration dates , etc . ) information
. Some domain name registries , often called network information centers ( NIC ) , also function as registrars to end - users . The major generic top - level
domain registries , such as for the com , net , org , info domains and others , use a registry - registrar model consisting of hundreds of domain name
registrars ( see lists at ICANN or VeriSign ) . In this method of management , the registry only manages the domain name database and the relationship with the
registrars . The registrants ( users of a domain name ) are customers of the registrar , in some cases through additional layers of resellers .
</item 10>

<item 11>
Domain name
External links Wikimedia Commons has media related to Domain name system . ( domain bias in web search ) a research by microsoft Domain Names at Curlie ( based
on DMOZ ) Icann New gTLD Program Factsheet - October 2009 ( PDF ) IANA Two letter Country Code TLD ICANN - Internet Corporation for Assigned Names and Numbers
Internic.net , public information regarding Internet domain name registration services Internet Domain Names : Background and Policy Issues Congressional
Research Service RFC 1034 , Domain Names -- Concepts and Facilities , an Internet Protocol Standard RFC 1035 , Domain Names -- Implementation and Specification
, an Internet Protocol Standard UDRP , Uniform Domain - Name Dispute - Resolution Policy Special use domain names ( hide ) Website management Concepts
Overselling Web document Web content Web content lifecycle Web hosting service Web server Webmaster Website governance Web hosting control panels ( comparison )
AlternC cPanel DirectAdmin Domain Technologie Control GNUPanel H - Sphere i - MSCP InterWorx ISPConfig Kloxo Plesk Usermin Webmin Top - level domain registries
Afilias CentralNic CIRA Donuts Neustar OVH Public Interest Registry Uniregistry Verisign Domain name managers and registrars AusRegistry CZ.
</item 11>

<item 12>
Domain name
Domain name space Today , the Internet Corporation for Assigned Names and Numbers ( ICANN ) manages the top - level development and architecture of the Internet
domain name space . It authorizes domain name registrars , through which domain names may be registered and reassigned . The hierarchical domain name system ,
organized into zones , each served by domain name servers . The domain name space consists of a tree of domain names . Each node in the tree holds information
associated with the domain name . The tree sub-divides into zones beginning at the DNS root zone . Domain name syntax A domain name consists of one or more
parts , technically called labels , that are conventionally concatenated , and delimited by dots , such as example.com . The right-most label conveys the top -
level domain ; for example , the domain name www.example.com belongs to the top - level domain com . The hierarchy of domains descends from the right to the
left label in the name ; each label to the left specifies a subdivision , or subdomain of the domain to the right .
</item 12>

<item 13>
Domain name
Many registrars have implemented domain name suggestion tools which search domain name databases and suggest available alternative domain names related to
keywords provided by the user . Resale of domain names Main article : List of most expensive domain names The business of resale of registered domain names is
known as the domain aftermarket . Various factors influence the perceived value or market value of a domain name . Most of the high - prize domain sales are
carried out privately . Domain name confusion Intercapping is often used to emphasize the meaning of a domain name . However , DNS names are not case -
sensitive , and some names may be misinterpreted in certain uses of capitalization . For example : Who Represents , a database of artists and agents , chose
whorepresents.com , which can be misread as whore presents . Similarly , a therapists ' network is named therapistfinder.com . In such situations , the proper
meaning may be clarified by use of hyphens in the domain name . For instance , Experts Exchange , a programmers ' discussion site , for a long time used
expertsexchange.com , but ultimately changed the name to experts-exchange.com .
</item 13>

<item 14>
Domain name
Hostnames impose restrictions on the characters allowed in the corresponding domain name . A valid hostname is also a valid domain name , but a valid domain
name may not necessarily be valid as a hostname . Top - level domains The top - level domains ( TLDs ) such as com , net and org are the highest level of domain
names of the Internet . Top - level domains form the DNS root zone of the hierarchical Domain Name System . Every domain name ends with a top - level domain
label . When the Domain Name System was devised in the 1980s , the domain name space was divided into two main groups of domains . The country code top - level
domains ( ccTLD ) were primarily based on the two - character territory codes of ISO - 3166 country abbreviations . In addition , a group of seven generic top -
level domains ( gTLD ) was implemented which represented a set of categories of names and multi-organizations . These were the domains gov , edu , com , mil ,
org , net , and int . During the growth of the Internet , it became desirable to create additional generic top - level domains .
</item 14>

<item 15>
Domain name
Administration The right to use a domain name is delegated by domain name registrars , which are accredited by the Internet Corporation for Assigned Names and
Numbers ( ICANN ) , the organization charged with overseeing the name and number systems of the Internet . In addition to ICANN , each top - level domain ( TLD
) is maintained and serviced technically by an administrative organization operating a registry . A registry is responsible for maintaining the database of
names registered within the TLD it administers . The registry receives registration information from each domain name registrar authorized to assign names in
the corresponding TLD and publishes the information using a special service , the WHOIS protocol . Registries and registrars usually charge an annual fee for
the service of delegating a domain name to a user and providing a default set of name servers . Often , this transaction is termed a sale or lease of the domain
name , and the registrant may sometimes be called an `` owner '' , but no such legal relationship is actually associated with the transaction , only the
exclusive right to use the domain name . More correctly , authorized users are known as `` registrants '' or as `` domain holders '' .
</item 15>

<item 16>
Domain name
Labels are always separated by the full stop ( period ) character in the textual name representation . Business models Domain names are often seen in analogy to
real estate in that domain names are foundations on which a website can be built , and the highest quality domain names , like sought - after real estate , tend
to carry significant value , usually due to their online brand - building potential , use in advertising , search engine optimization , and many other criteria
. A few companies have offered low - cost , below - cost or even free domain registration with a variety of models adopted to recoup the costs to the provider .
These usually require that domains be hosted on their website within a framework or portal that includes advertising wrapped around the domain holder 's content
, revenue from which allows the provider to recoup the costs . Domain registrations were free of charge when the DNS was new . A domain holder may provide
infinite number of subdomains in their domain . For example , the owner of example.org could provide subdomains such as foo.example.org and foo.bar.example.org
to interested parties . Many desirable domain names are already assigned and users must search for other acceptable names , using Web - based search features ,
or WHOIS and dig operating system tools .
</item 16>

<item 17>
Domain name
Use in web site hosting The domain name is a component of a uniform resource locator ( URL ) used to access web sites , for example : URL :
http://www.example.net/index.html Top - level domain : net Second - level domain : example Host name : www A domain name may point to multiple IP addresses to
provide server redundancy for the services offered , a feature that is used to manage the traffic of large , popular web sites . Web hosting services , on the
other hand , run servers that are typically assigned only one or a few addresses while serving websites for many domains , a technique referred to as virtual
web hosting . Such IP address overloading requires that each request identifies the domain name being referenced , for instance by using the HTTP request header
field Host : , or Server Name Indication . Abuse and regulation Critics often claim abuse of administrative power over domain names . Particularly noteworthy
was the VeriSign Site Finder system which redirected all unregistered . com and . net domains to a VeriSign webpage .
</item 17>

<item 18>
Domain name
Host names appear as a component in Uniform Resource Locators ( URLs ) for Internet resources such as web sites ( e.g. , en.wikipedia.org ) . Domain names are
also used as simple identification labels to indicate ownership or control of a resource . Such examples are the realm identifiers used in the Session
Initiation Protocol ( SIP ) , the Domain Keys used to verify DNS domains in e-mail systems , and in many other Uniform Resource Identifiers ( URIs ) . An
important function of domain names is to provide easily recognizable and memorizable names to numerically addressed Internet resources . This abstraction allows
any resource to be moved to a different physical location in the address topology of the network , globally or locally in an intranet . Such a move usually
requires changing the IP address of a resource and the corresponding translation of this IP address to and from its domain name . Domain names are used to
establish a unique identity . Organizations can choose a domain name that corresponds to their name , helping Internet users to reach them easily . A generic
domain is a name that defines a general category , rather than a specific or personal instance , for example , the name of an industry , rather than a company
name .
</item 18>

<item 19>
Domain name
Domain name - wikipedia Domain name Jump to : navigation , search This article is about domain names in the Internet . For other uses , see Domain . The
hierarchy of labels in a fully qualified domain name . A domain name is an identification string that defines a realm of administrative autonomy , authority or
control within the Internet . Domain names are formed by the rules and procedures of the Domain Name System ( DNS ) . Any name registered in the DNS is a domain
name . Domain names are used in various networking contexts and for application - specific naming and addressing purposes . In general , a domain name
represents an Internet Protocol ( IP ) resource , such as a personal computer used to access the Internet , a server computer hosting a web site , or the web
site itself or any other service communicated via the Internet . In 2017 , 330.6 million domain names had been registered . Domain names are organized in
subordinate levels ( subdomains ) of the DNS root domain , which is nameless .
</item 19>

<item 20>
Domain name
Name servers . Most registrars provide two or more name servers as part of the registration service . However , a registrant may specify its own authoritative
name servers to host a domain 's resource records . The registrar 's policies govern the number of servers and the type of server information required . Some
providers require a hostname and the corresponding IP address or just the hostname , which must be resolvable either in the new domain , or exist elsewhere .
Based on traditional requirements ( RFC 1034 ) , typically a minimum of two servers is required . Domain names may be formed from the set of alphanumeric ASCII
characters ( a-z , A-Z , 0 - 9 ) , but characters are case - insensitive . In addition the hyphen ( U + 002D ) is permitted if it is surrounded by characters ,
digits or hyphens , although it is not to start or end a label . Labels are always separated by the full stop ( period ) character in the textual name
representation .
</item 20>
=== END ITEM id=79dde5e85a7c9a54 ===

=== ITEM id=382f99a6475c8af4 ===
Gold sentences and facts:
Sentence 0: Samantha Cristoforetti (] ; born 26 April 1977 in Milan) is an Italian European Space Agency astronaut, Italian Air Force pilot and engineer.
  Fact 0.0: Samantha Cristoforetti was born 26 April 1977 in Milan.
  Fact 0.1: Samantha Cristoforetti is an Italian European Space Agency astronaut.
  Fact 0.2: Samantha Cristoforetti is an Italian Air Force pilot.
  Fact 0.3: Samantha Cristoforetti is an Italian engineer.
Sentence 1: Jean-Loup Jacques Marie Chrétien (born 20 August 1938) is a French retired "Général de Brigade" (brigadier general) in the "Armée de l'Air" (French air force), and a former CNES spationaut.
  Fact 1.0: Jean-Loup Jacques Marie Chrétien was born 20 August 1938.
  Fact 1.1: Jean-Loup Jacques Marie Chrétien is French.
  Fact 1.2: Jean-Loup Jacques Marie Chrétien is retired.
  Fact 1.3: Jean-Loup Jacques Marie Chrétien holds the rank of Général de Brigade (brigadier general).
  Fact 1.4: Jean-Loup Jacques Marie Chrétien served as a general in the Armée de l'Air (French air force).
  Fact 1.5: Jean-Loup Jacques Marie Chrétien is a former CNES spationaut.

Retrieved items:
<item 1>
ISSpresso
ISSpresso is the first espresso coffee machine designed for use in space, produced for the International Space Station by Argotec and Lavazza in a
public-private partnership with the Italian Space Agency (ASI).

 The first espresso coffee was drunk in space by astronaut Samantha Cristoforetti on 3 May 2015.

 ISSpresso is one of nine experiments selected by the Italian Space Agency for the Futura mission.
</item 1>

<item 2>
Alain Jessua
Alain Jessua (born 16 January 1932) is a French film director and screenwriter.

 He directed ten films between 1956 and 1997.

 He worked as assistant director for Jacques Becker on the set of "Casque d'or", with Max Ophüls for "Madame de..." and "Lola Montès" and with Marcel Carné on
"Wasteland". "

Léon la lune" his first short film won the influential Prix Jean Vigo in 1957.

 He directed first feature film in 1963 "La vie à l'envers" that won Best First Film at Venice Film Festival, in 1964.
</item 2>

<item 3>
Christer Fuglesang
Arne Christer Fuglesang (] ) (born March 18, 1957 in Stockholm) is a Swedish physicist and an ESA astronaut.

 He was first launched aboard the STS-116 Space Shuttle mission on December 10, 2006, at 01:47 GMT, making him the first Swedish citizen in space.
</item 3>

<item 4>
Annie Belle
Annie Brilland (born 10 December 1956) is a French actress and social worker.

 Her acting career began in 1974 and throughout the seventies, has had a series of varied roles in both French and Italian cinema, working with such directors
as Jean Rollin, Ruggero Deodato and Joe D'Amato.
</item 4>

<item 5>
Sigmund Jähn
Sigmund Werner Paul Jähn (born 13 February 1937) is a German cosmonaut and pilot, who in 1978 became the first East German (and German native) to fly in space
as part of the Soviet Union's Interkosmos programme.
</item 5>

<item 6>
Jean-Loup Puget
Jean-Loup Puget (born 7 March 1947) is a French astrophysicist.

 His current research interests lie in the Cosmic Microwave Background.

 Jean-Loup Puget and his collaborators reported the first identification of the Cosmic infrared background using COBE data.

 He is also, along with Alain Léger, credited with the origin of the hypothesis that the series of infrared lines observed in numerous astrophysical objects are
caused by emission from polycyclic aromatic hydrocarbons.

 He is currently principal investigator of the HFI module of the Planck space mission.
</item 6>

<item 7>
Marie-Josée Lord
Marie-Josée Lord is a Haitian-born Canadian soprano.

 Lord was adopted from Haiti at the age of six and grew up in Lévis.

 She made her professional debut as Liù in Turandot in 2003 at the Opéra de Québec.

 She was particularly noted for her Suor Angelica in 2006.

 Her debut album of arias was released in 2011, becoming one of the Canadian label Atma's best-selling recordings.
</item 7>

<item 8>
The profiles cover NASA computer scientist Annie Easley and space espresso: ISSpresso’s first in-space coffee, brewed by Samantha Cristoforetti in 2015. They
describe astrophysicist Jean-Loup Puget; missions Soyuz TM-7/T-6 and French astronaut Jean-Loup Chrétien; Patrick Baudry; Project Highwater; Apollo 7;
SpaceShipOne’s first privately funded human spaceflight; the Soyuz rocket; Lockheed test pilot John Christiansen
</item 8>

<item 9>
Jean-Loup Chrétien
Jean-Loup Jacques Marie Chrétien (born 20 August 1938) is a French retired "Général de Brigade" (brigadier general) in the "Armée de l'Air" (French air force),
and a former CNES spationaut.

 He flew on two Franco-Soviet space missions and a NASA Space Shuttle mission.

 Chrétien was the first Frenchman and the first western European in space.
</item 9>

<item 10>
Soyuz TM-7
Soyuz TM-7 was the seventh manned spacecraft to dock with the Soviet Space Station Mir.

 Its launch in November 1988 represented the start of the fourth long duration expedition, Mir EO-4, as it carried two more Soviet cosmonauts, Sergei Krikalyov
and Alexander Volkov, to the station.

 They would join the third crew member of EO-4, cosmonaut/physician Valeri Polyakov, who was on Mir for the second half of EO-3.

 Also launched by Soyuz TM-7 was French astronaut Jean-Loup Chrétien, who would take part in the 24-day French mission known as Mir Aragatz.

 The spacecraft Soyuz TM-7 remained docked to Mir for the duration of EO-4.

 At the end of EO-4 in April 1989, due to delays in the launch schedule, Mir was left unmanned, and all three EO-4 crew members were transported back to Earth.
</item 10>

<item 11>
Claude Nicollier
Claude Nicollier (born 2 September 1944 in Vevey, Switzerland) is the first astronaut from Switzerland.

 He has flown on four Space Shuttle missions.

 His first spaceflight (STS-46) was in 1992, and his final spaceflight (STS-103) was in 1999.

 He took part in two servicing missions to the Hubble Space Telescope (called STS-61 and STS-103).

 During his final spaceflight he participated in a spacewalk, becoming the first European Space Agency astronaut to do so during a Space Shuttle mission
(previous ESA astronauts conducted spacewalks aboard "Mir", see List of spacewalks and moonwalks 1965–1999).

 In 2000 he was assigned to the Astronaut Office Extravehicular Activity Branch, while maintaining a position as Lead ESA Astronaut in Houston.

 Nicollier retired from ESA in April 2007.
</item 11>

<item 12>
Jean-François Clervoy
Jean-François André Clervoy (born 19 November 1958) is a French engineer and a CNES and ESA astronaut.

 He is a veteran of three NASA Space Shuttle missions.
</item 12>

<item 13>
Philippe Perrin
Philippe Perrin (Colonel, French Air Force) (born January 6, 1963) is a French test pilot and former CNES and European Space Agency astronaut.
</item 13>

<item 14>
Louisa Adams
Louisa Catherine Johnson Adams (February 12, 1775 – May 15, 1852), wife of John Quincy Adams, was First Lady of the United States from 1825 to 1829.

 The daughter of the American Consul in London, she was the first First Lady to be born outside the United States, or outside areas that were later to become
part of the United States, such as the Thirteen Colonies – a distinction that would not be replicated until 192 years later by Melania Trump.
</item 14>

<item 15>
John Christiansen
John “Chris” Christiansen (May 1, 1923 － September 12, 1998) was the chief military test pilot for Lockheed California Company for over 30 years.

 He might be most known for having performed Lockheed S-3 Viking's maiden flight on January 21, 1972.

 His assignments also included the initial test flights of Lockheed P-3 Orion.

 Christiansen was born in Oslo, Norway in 1923 and became an American citizen in 1939.

 He later served in the U.S. Navy during World War II and the Korean Conflict.

 He began experimental flying for Lockheed Martin in 1953, and worked there until his retirement in 1984.

 He was a fellow at Society of Experimental Test Pilots.
</item 15>

<item 16>
Soyuz T-6
Soyuz T-6 was a manned spaceflight to Earth orbit to the Salyut 7 space station in 1982.

 Along with two Soviet cosmonauts, the crew included a Frenchman, Jean-Loup Chrétien.
</item 16>

<item 17>
Guylaine Maroist
Guylaine Maroist is a Canadian journalist, filmmaker, musician, scriptwriter and film director.

 She is well known for her documentary productions such as "Gentilly or Not To Be", "Time Bombs", "The Disunited States of Canada", and "God Save Justin
Trudeau".

 In 2011 she received the Governor General’s History Award for Popular History (The Pierre Berton Award) for her TV documentary series "J’ai la mémoire qui
tourne" ("My Memories On a Roll").

 She is President of Productions de la Ruelle, a documentary film production company in Montreal, and President of Les Artistes pour la Paix, a Quebec NGO
advocating peace and nuclear disarmament.
</item 17>

<item 18>
Patrick Baudry
Patrick Pierre Roger Baudry (born March 6, 1946 in Cameroon), is a retired Lieutenant Colonel in the French Air Force and a former CNES astronaut.

 In 1985, he became the second French citizen in space, after Jean-Loup Chrétien, when he flew aboard NASA's Space Shuttle mission STS-51-G.
</item 18>

<item 19>
Samantha Cristoforetti
Samantha Cristoforetti (] ; born 26 April 1977 in Milan) is an Italian European Space Agency astronaut, Italian Air Force pilot and engineer.

 She holds the record for the longest uninterrupted spaceflight of a European astronaut (199 days, 16 hours), and until June 2017 held the record for the
longest single space flight by a woman until this was broken by Peggy Whitson.

 She is also the first Italian woman in space.

 Samantha Cristoforetti is also known as the first person who brewed an espresso coffee in space.
</item 19>

<item 20>
Ulf Merbold
Dr. Ulf Dietrich Merbold (born June 20, 1941) is the first West German citizen and second German native (after Sigmund Jähn) to have flown in space.

 He is also the first member of the European Space Agency Astronaut Corps to participate in a spaceflight mission and the first non-US citizen to reach orbit in
a US spacecraft.

 In 1983, he and Byron Lichtenberg became the first Payload Specialists to fly on the shuttle.
</item 20>
=== END ITEM id=382f99a6475c8af4 ===
