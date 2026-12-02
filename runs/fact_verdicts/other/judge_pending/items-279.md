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

=== ITEM id=29047be69d5fdeb8 ===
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
Small intestine
This occurs because the lipase is water - soluble but the fatty triglycerides are hydrophobic and tend to orient towards each other and away from the watery
intestinal surroundings . The bile salts emulsify the triglycerides in the watery surroundings until the lipase can break them into the smaller components that
are able to enter the villi for absorption . Some carbohydrates are degraded into simple sugars , or monosaccharides ( e.g. , glucose ) . Pancreatic amylase
breaks down some carbohydrates ( notably starch ) into oligosaccharides . Other carbohydrates pass undigested into the large intestine and further handling by
intestinal bacteria . Brush border enzymes take over from there . The most important brush border enzymes are dextrinase and glucoamylase , which further break
down oligosaccharides . Other brush border enzymes are maltase , sucrase and lactase . Lactase is absent in some adult humans and , for them , lactose , like
most poly - saccharides , is not digested in the small intestine . Some carbohydrates , such as cellulose , are not digested at all , despite being made of
multiple glucose units .
</item 1>

<item 2>
Human digestive system
The celiac artery supplies the liver , stomach , spleen and the upper 1 / 3 of the duodenum ( to the sphincter of Oddi ) and the pancreas with oxygenated blood
. Most of the blood is returned to the liver via the portal venous system for further processing and detoxification before returning to the systemic circulation
via the hepatic portal vein . The next branch from the abdominal aorta is the superior mesenteric artery , which supplies the regions of the digestive tract
derived from the midgut , which includes the distal 2 / 3 of the duodenum , jejunum , ileum , cecum , appendix , ascending colon , and the proximal 2 / 3 of the
transverse colon . The final branch which is important for the digestive system is the inferior mesenteric artery , which supplies the regions of the digestive
tract derived from the hindgut , which includes the distal 1 / 3 of the transverse colon , descending colon , sigmoid colon , rectum , and the anus above the
pectinate line . Nerve supply ( edit ) Dietary life rules , Japan , Edo period .
</item 2>

<item 3>
Human digestive system
These are then absorbed by villi on the intestinal wall . If fats are not absorbed in this way in the small intestine problems can arise later in the large
intestine which is not equipped to absorb fats . Bile also helps in the absorption of vitamin K from the diet . Bile is collected and delivered through the
common hepatic duct . This duct joins with the cystic duct to connect in a common bile duct with the gallbladder . Bile is stored in the gallbladder for release
when food is discharged into the duodenum and also after a few hours . Gallbladder ( edit ) The gallbladder is a hollow part of the biliary tract that sits just
beneath the liver , with the gallbladder body resting in a small depression . It is a small organ where the bile produced by the liver is stored , before being
released into the small intestine . Bile flows from the liver through the bile ducts and into the gall bladder for storage . The bile is released in response to
cholecystokinin ( CCK ) a peptide hormone released from the duodenum .
</item 3>

<item 4>
Human digestive system
system primary Bone marrow Thymus secondary Spleen Lymph node CNS equivalent Glymphatic system Nervous system Brain Spinal cord Nerve Sensory system Ear Eye
Integumentary system Skin Subcutaneous tissue Breast Mammary gland Immune system Myeloid Myeloid immune system Lymphoid Lymphoid immune system Respiratory
system Upper Nose Nasopharynx Larynx Lower Trachea Bronchus Lung Digestive system Mouth Salivary gland Tongue upper GI Oropharynx Laryngopharynx Esophagus
Stomach lower GI Small intestine Appendix Colon Rectum Anus accessory Liver Biliary tract Pancreas Urinary system Genitourinary system Kidney Ureter Bladder
Urethra Reproductive system Female Uterus Vagina Vulva Ovary Placenta Male Scrotum Penis Prostate Testicle Seminal vesicle Endocrine system Pituitary Pineal
Thyroid Parathyroid Adrenal Islets of Langerhans Medicine portal Metabolism portal Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Human_digestive_system&oldid=838545362 '' Categories : Organ systems Digestive system Metabolism
</item 4>

<item 5>
Human digestive system
Most of the digestion of food takes place in the small intestine . Water and some minerals are reabsorbed back into the blood in the colon of the large
intestine . The waste products of digestion ( feces ) are defecated from the anus via the rectum . Contents ( hide ) 1 Components 1.1 Mouth 1.1. 1 Salivary
glands 1.1. 1.1 Saliva 1.1. 2 Tongue 1.1. 2.1 Taste 1.1. 3 Teeth 1.1. 4 Epiglottis 1.2 Pharynx 1.3 Esophagus 1.4 Diaphragm 1.5 Stomach 1.6 Spleen 1.7 Liver 1.7.
1 Bile 1.7. 2 Gallbladder 1.8 Pancreas 1.9 Lower gastrointestinal tract 1.9. 1 Small intestine 1.9. 2 Cecum 1.9.
</item 5>

<item 6>
Human digestive system
The mucus component lubricates the walls of the intestine . When the digested food particles are reduced enough in size and composition , they can be absorbed
by the intestinal wall and carried to the bloodstream . The first receptacle for this chyme is the duodenal bulb . From here it passes into the first of the
three sections of the small intestine , the duodenum . ( The next section is the jejunum and the third is the ileum ) . The duodenum is the first and shortest
section of the small intestine . It is a hollow , jointed C - shaped tube connecting the stomach to the jejunum . It starts at the duodenal bulb and ends at the
suspensory muscle of duodenum . The attachment of the suspensory muscle to the diaphragm is thought to help the passage of food by making a wider angle at its
attachment . Most food digestion takes place in the small intestine . Segmentation contractions act to mix and move the chyme more slowly in the small intestine
allowing more time for absorption ( and these continue in the large intestine ) .
</item 6>

<item 7>
Human digestive system
1 Small intestine 1.9. 2 Cecum 1.9. 3 Large intestine 2 Blood supply 3 Nerve supply 4 Development 5 Clinical significance 5.1 In pregnancy 6 See also 7
References Components ( edit ) Historical depiction of the digestive system , 17th century Persia There are several organs and other components involved in the
digestion of food . The organs known as the accessory digestive glands are the liver , gall bladder and pancreas . Other components include the mouth , salivary
glands , tongue , teeth and epiglottis . The largest structure of the digestive system is the gastrointestinal tract ( GI tract ) . This starts at the mouth and
ends at the anus , covering a distance of about nine ( 9 ) metres . The largest part of the GI tract is the colon or large intestine . Water is absorbed here
and the remaining waste matter is stored prior to defecation . Most of the digestion of food takes place in the small intestine . A major digestive organ is the
stomach . Within its mucosa are millions of embedded gastric glands . Their secretions are vital to the functioning of the organ .
</item 7>

<item 8>
Human digestive system
Chyle is then transported through the lymphatic system to the rest of the body . The suspensory muscle marks the end of the duodenum and the division between
the upper gastrointestinal tract and the lower GI tract . The digestive tract continues as the jejunum which continues as the ileum . The jejunum , the
midsection of the small intestine contains circular folds , flaps of doubled mucosal membrane which partially encircle and sometimes completely encircle the
lumen of the intestine . These folds together with villi serve to increase the surface area of the jejunum enabling an increased absorption of digested sugars ,
amino acids and fatty acids into the bloodstream . The circular folds also slow the passage of food giving more time for nutrients to be absorbed . The last
part of the small intestine is the ileum . This also contains villi and vitamin B12 ; bile acids and any residue nutrients are absorbed here . When the chyme is
exhausted of its nutrients the remaining waste material changes into the semi-solids called feces , which pass to the large intestine , where bacteria in the
gut flora further break down residual proteins and starches .
</item 8>

<item 9>
Small intestine
The three major classes of nutrients that undergo digestion are proteins , lipids ( fats ) and carbohydrates : Proteins are degraded into small peptides and
amino acids before absorption . Chemical breakdown begins in the stomach and continues in the small intestine . Proteolytic enzymes , including trypsin and
chymotrypsin , are secreted by the pancreas and cleave proteins into smaller peptides . Carboxypeptidase , which is a pancreatic brush border enzyme , splits
one amino acid at a time . Aminopeptidase and dipeptidase free the end amino acid products . Lipids ( fats ) are degraded into fatty acids and glycerol .
Pancreatic lipase breaks down triglycerides into free fatty acids and monoglycerides . Pancreatic lipase works with the help of the salts from the bile secreted
by the liver and stored in the gall bladder . Bile salts attach to triglycerides to help emulsify them , which aids access by pancreatic lipase .
</item 9>

<item 10>
Small intestine
The jejunum is the midsection of the small intestine , connecting the duodenum to the ileum . It is about 2.5 m long , and contains the plicae circulares , and
villi that increase its surface area . Products of digestion ( sugars , amino acids , and fatty acids ) are absorbed into the bloodstream here . The suspensory
muscle of duodenum marks the division between the duodenum and the jejunum . The ileum : The final section of the small intestine . It is about 3 m long , and
contains villi similar to the jejunum . It absorbs mainly vitamin B12 and bile acids , as well as any other remaining nutrients . The ileum joins to the cecum
of the large intestine at the ileocecal junction . The jejunum and ileum are suspended in the abdominal cavity by mesentery . The mesentery is part of the
peritoneum . Arteries , veins , lymph vessels and nerves travel within the mesentery . Blood supply ( edit ) The small intestine receives a blood supply from
the coeliac trunk and the superior mesenteric artery .
</item 10>

<item 11>
Small intestine
This is because the cellulose is made out of beta - glucose , making the inter-monosaccharidal bindings different from the ones present in starch , which
consists of alpha - glucose . Humans lack the enzyme for splitting the beta - glucose - bonds , something reserved for herbivores and bacteria from the large
intestine . Absorption ( edit ) Digested food is now able to pass into the blood vessels in the wall of the intestine through either diffusion or active
transport . The small intestine is the site where most of the nutrients from ingested food are absorbed . The inner wall , or mucosa , of the small intestine is
lined with simple columnar epithelial tissue . Structurally , the mucosa is covered in wrinkles or folds called plicae circulares , which are considered
permanent features in the wall of the organ . They are distinct from rugae which are considered non-permanent or temporary allowing for distention and
contraction . From the plicae circulares project microscopic finger - like pieces of tissue called villi ( Latin for `` shaggy hair '' ) . The individual
epithelial cells also have finger - like projections known as microvilli .
</item 11>

<item 12>
Small intestine
The individual epithelial cells also have finger - like projections known as microvilli . The functions of the plicae circulares , the villi , and the
microvilli are to increase the amount of surface area available for the absorption of nutrients , and to limit the loss of said nutrients to intestinal fauna .
Each villus has a network of capillaries and fine lymphatic vessels called lacteals close to its surface . The epithelial cells of the villi transport nutrients
from the lumen of the intestine into these capillaries ( amino acids and carbohydrates ) and lacteals ( lipids ) . The absorbed substances are transported via
the blood vessels to different organs of the body where they are used to build complex substances such as the proteins required by our body . The material that
remains undigested and unabsorbed passes into the large intestine . Absorption of the majority of nutrients takes place in the jejunum , with the following
notable exceptions : Iron is absorbed in the duodenum . Vitamin B12 and bile salts are absorbed in the terminal ileum . Water is absorbed by osmosis and lipids
by passive diffusion throughout the small intestine .
</item 12>

<item 13>
Human digestive system
Human digestive system - wikipedia Human digestive system This is the latest accepted revision , reviewed on 27 April 2018 . Jump to : navigation , search See
also gastrointestinal tract . `` Digestive system '' and `` alimentary system '' redirect here . For digestive systems of non-human animals , see Digestion .
Human digestive system Human digestive system Details Identifiers Latin Systema digestorium MeSH D004064 TA A05. 0.00. 000 FMA 7152 Anatomical terminology (
edit on Wikidata ) The human digestive system consists of the gastrointestinal tract plus the accessory organs of digestion ( the tongue , salivary glands ,
pancreas , liver , and gallbladder ) . In this system , the process of digestion has many stages , the first of which starts in the mouth . Digestion involves
the breakdown of food into smaller and smaller components , until they can be absorbed and assimilated into the body . Chewing , in which food is mixed with
saliva begins the process of digestion . This produces a bolus which can be swallowed down the esophagus and into the stomach .
</item 13>

<item 14>
Human digestive system
This breaks down fats to some degree though is not as efficient as the pancreatic lipase . The pylorus , the lowest section of the stomach which attaches to the
duodenum via the pyloric canal , contains countless glands which secrete digestive enzymes including gastrin . After an hour or two , a thick semi-liquid called
chyme is produced . When the pyloric sphincter , or valve opens , chyme enters the duodenum where it mixes further with digestive enzymes from the pancreas ,
and then passes through the small intestine , where digestion continues . When the chyme is fully digested , it is absorbed into the blood . 95 % of absorption
of nutrients occurs in the small intestine . Water and minerals are reabsorbed back into the blood in the colon of the large intestine , where the environment
is slightly acidic . Some vitamins , such as biotin and vitamin K produced by bacteria in the gut flora of the colon are also absorbed . The parietal cells in
the fundus of the stomach , produce a glycoprotein called intrinsic factor which is essential for the absorption of vitamin B12 .
</item 14>

<item 15>
Small intestine
Lower Small intestine Microanatomy Intestinal villus Intestinal gland Enterocyte Enteroendocrine cell Goblet cell Paneth cell Duodenum Suspensory muscle Major
duodenal papilla Minor duodenal papilla Duodenojejunal flexure Brunner 's glands Jejunum No substructures Ileum Ileocecal valve Peyer 's patches Microfold cell
Large intestine Cecum Appendix Colon Ascending colon Hepatic flexure Transverse colon Splenic flexure Descending colon Sigmoid colon Continuous taenia coli
haustra epiploic appendix Rectum Transverse folds Ampulla Anal canal Anus Anal columns Anal valves Anal sinuses Pectinate line Internal anal sphincter
Intersphincteric groove External anal sphincter Wall Serosa / Adventitia Subserosa Muscular layer Submucosa Circular folds Mucosa Muscularis mucosa GND :
4013218 - 3 NDL : 00987719 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Small_intestine&oldid=837499657 '' Categories : Abdomen Digestive system
Organs ( anatomy ) Hidden categories : Pages with unresolved properties CS1
</item 15>

<item 16>
Human digestive system
excluding the mouth Upper Pharynx Muscles Spaces peripharyngeal retropharyngeal parapharyngeal retrovisceral danger prevertebral Pterygomandibular raphe
Pharyngeal raphe Buccopharyngeal fascia Pharyngobasilar fascia Piriform sinus Esophagus Sphincters upper lower glands Stomach Curvatures greater lesser Angular
incisure Cardia Body Fundus Pylorus antrum canal sphincter Gastric mucosa Gastric folds Microanatomy Gastric pits Gastric glands Cardiac glands Fundic glands
Pyloric glands Foveolar cell Parietal cell Gastric chief cell Enterochromaffin - like cell Lower Small intestine Microanatomy Intestinal villus Intestinal gland
Enterocyte Enteroendocrine cell Goblet cell Paneth cell Duodenum Suspensory muscle Major duodenal papilla Minor duodenal papilla Duodenojejunal flexure Brunner
's glands Jejunum No substructures Ileum Ileocecal valve Peyer 's patches Microfold cell Large intestine Cecum Appendix Colon Ascending colon Hepatic flexure
Transverse colon Splenic flexure
</item 16>

<item 17>
Small intestine
Water is absorbed by osmosis and lipids by passive diffusion throughout the small intestine . Sodium bicarbonate is absorbed by active transport and glucose and
amino acid co-transport Fructose is absorbed by facilitated diffusion . Immunological ( edit ) The small intestine supports the body 's immune system . The
presence of gut flora appears to contribute positively to the host 's immune system . Peyer 's patches , located within the ileum of the small intestine , are
an important part of the digestive tract 's local immune system . They are part of the lymphatic system , and provide a site for antigens from potentially
harmful bacteria or other microorganisms in the digestive tract to be sampled , and subsequently presented to the immune system . Gene and protein expression (
edit ) Further information : Bioinformatics § Gene and protein expression About 20,000 protein coding genes are expressed in human cells and 70 % of these genes
are expressed in the normal duodenum . Some 300 of these genes are more specifically expressed in the duodenum with very few genes expressed only in the small
intestine .
</item 17>

<item 18>
Small intestine
Small intestine - wikipedia Small intestine Jump to : navigation , search Small Intestine Diagram showing the small intestine and surrounding structures Details
System Digestive system Artery Superior mesenteric artery Vein Hepatic portal vein Nerve Celiac ganglia , vagus Lymph Intestinal lymph trunk Identifiers Latin
Intestinum tenue MeSH D007421 TA A05. 6.01. 001 FMA 7200 Anatomical terminology ( edit on Wikidata ) The small intestine or small bowel is the part of the
gastrointestinal tract between the stomach and the large intestine , and is where most of the end absorption of food takes place . The small intestine has three
distinct regions -- the duodenum , jejunum , and ileum . The duodenum is the shortest part of the small intestine and is where preparation for absorption begins
. It also receives bile and pancreatic juice through the pancreatic duct , controlled by the sphincter of Oddi . The primary function of the small intestine is
the absorption of nutrients and minerals from food , using small finger - like protrusions called villi .
</item 18>

<item 19>
Human digestive system
Cystic duct Common bile duct Ampulla of Vater Sphincter of Oddi Cells Cholecystocyte Pancreas Gross Tail Body Neck Head ( Uncinate process ) Ducts main
accessory Microanatomy Pancreatic islets Centroacinar cell Stellate cell Physiology of the gastrointestinal system GI tract Upper Exocrine Chief cells
Pepsinogen Parietal cells Gastric acid Intrinsic factor Foveolar cells HCO Mucus Goblet cells Mucus Processes Swallowing Vomiting Fluids Saliva Gastric acid
Lower Enteric nervous system Submucous plexus Myenteric plexus Endocrine / paracrine G cells gastrin D cells somatostatin ECL cells Histamine enterogastrone : I
cells CCK K cells GIP S cells secretin Enteroendocrine cells Enterochromaffin cell APUD cell Fluids Intestinal juice Processes Segmentation contractions
Migrating motor complex Borborygmus Defecation Either / both Processes Peristalsis ( Interstitial cell of Cajal Basal electrical rhythm ) Gastrocolic reflex
Digestion Enterocyte Accessory Fluids Bile Pancreatic juice Processes
</item 19>

<item 20>
Human digestive system
In the duodenum , pancreatic lipase is secreted together with a co-enzyme , colipase to further digest the fat content of the chyme . From this breakdown ,
smaller particles of emulsified fats called chylomicrons are produced . There are also digestive cells called enterocytes lining the intestines ( the majority
being in the small intestine ) . They are unusual cells in that they have villi on their surface which in turn have innumerable microvilli on their surface .
All these villi make for a greater surface area , not only for the absorption of chyme but also for its further digestion by large numbers of digestive enzymes
present on the microvilli . The chylomicrons are small enough to pass through the enterocyte villi and into their lymph capillaries called lacteals . A milky
fluid called chyle , consisting mainly of the emulsified fats of the chylomicrons , results from the absorbed mix with the lymph in the lacteals . Chyle is then
transported through the lymphatic system to the rest of the body .
</item 20>
=== END ITEM id=29047be69d5fdeb8 ===

=== ITEM id=9aeadfcbc087932f ===
Gold sentences and facts:
Sentence 0: Within eukaryotic cells , DNA is organized into long structures called chromosomes . During cell division these chromosomes are duplicated in the process of DNA replication , providing each cell its own complete set of chromosomes . Eukaryotic organisms ( animals , plants , fungi and protists ) store most of their DNA inside the cell nucleus and some of their DNA in organelles , such as mitochondria or chloroplasts . In contrast prokaryotes ( bacteria and archaea ) store their DNA only in the cytoplasm . Within the eukaryotic chromosomes , chromatin proteins such as histones compact and organize DNA . These compact structures guide the interactions between DNA and other proteins , helping control which parts of the DNA are transcribed .
  Fact 0.0: Within eukaryotic cells, DNA is organized into long structures called chromosomes.
  Fact 0.1: During cell division, chromosomes are duplicated in the process of DNA replication.
  Fact 0.2: DNA replication during cell division provides each cell its own complete set of chromosomes.
  Fact 0.3: Eukaryotic organisms (animals, plants, fungi and protists) store most of their DNA inside the cell nucleus.
  Fact 0.4: Eukaryotic organisms store some of their DNA in organelles, such as mitochondria or chloroplasts.
  Fact 0.5: Prokaryotes (bacteria and archaea) store their DNA only in the cytoplasm, in contrast to eukaryotes.
  Fact 0.6: Within eukaryotic chromosomes, chromatin proteins such as histones compact and organize DNA.
  Fact 0.7: The compact structures formed by chromatin proteins guide the interactions between DNA and other proteins.
  Fact 0.8: The compact structures formed by chromatin proteins help control which parts of the DNA are transcribed.
Sentence 1: Genomic DNA is tightly and orderly packed in the process called DNA condensation , to fit the small available volumes of the cell . In eukaryotes , DNA is located in the cell nucleus , with small amounts in mitochondria and chloroplasts . In prokaryotes , the DNA is held within an irregularly shaped body in the cytoplasm called the nucleoid . The genetic information in a genome is held within genes , and the complete set of this information in an organism is called its genotype . A gene is a unit of heredity and is a region of DNA that influences a particular characteristic in an organism . Genes contain an open reading frame that can be transcribed , and regulatory sequences such as promoters and enhancers , which control transcription of the open reading frame .
  Fact 1.0: Genomic DNA is tightly and orderly packed in a process called DNA condensation.
  Fact 1.1: DNA condensation fits genomic DNA into the small available volumes of the cell.
  Fact 1.2: In eukaryotes, DNA is located in the cell nucleus, with small amounts in mitochondria and chloroplasts.
  Fact 1.3: In prokaryotes, DNA is held within an irregularly shaped body in the cytoplasm called the nucleoid.
  Fact 1.4: The genetic information in a genome is held within genes.
  Fact 1.5: The complete set of genetic information in an organism is called its genotype.
  Fact 1.6: A gene is a unit of heredity.
  Fact 1.7: A gene is a region of DNA that influences a particular characteristic in an organism.
  Fact 1.8: Genes contain an open reading frame that can be transcribed.
  Fact 1.9: Genes contain regulatory sequences such as promoters and enhancers.
  Fact 1.10: The regulatory sequences such as promoters and enhancers control transcription of the open reading frame.
Sentence 2: DNA usually occurs as linear chromosomes in eukaryotes , and circular chromosomes in prokaryotes . The set of chromosomes in a cell makes up its genome ; the human genome has approximately 3 billion base pairs of DNA arranged into 46 chromosomes . The information carried by DNA is held in the sequence of pieces of DNA called genes . Transmission of genetic information in genes is achieved via complementary base pairing . For example , in transcription , when a cell uses the information in a gene , the DNA sequence is copied into a complementary RNA sequence through the attraction between the DNA and the correct RNA nucleotides . Usually , this RNA copy is then used to make a matching protein sequence in a process called translation , which depends on the same interaction between RNA nucleotides . In alternative fashion , a cell may simply copy its genetic information in a process called DNA replication . The details of these functions are covered in other articles ; here the focus is on the interactions between DNA and other molecules that mediate the function of the genome .
  Fact 2.0: DNA usually occurs as linear chromosomes in eukaryotes.
  Fact 2.1: DNA usually occurs as circular chromosomes in prokaryotes.
  Fact 2.2: The set of chromosomes in a cell makes up its genome.
  Fact 2.3: The human genome has approximately 3 billion base pairs of DNA.
  Fact 2.4: The human genome's DNA is arranged into 46 chromosomes.
  Fact 2.5: The information carried by DNA is held in the sequence of pieces of DNA called genes.
  Fact 2.6: Transmission of genetic information in genes is achieved via complementary base pairing.
  Fact 2.7: In transcription, when a cell uses the information in a gene, the DNA sequence is copied into a complementary RNA sequence.
  Fact 2.8: The copying in transcription happens through attraction between the DNA and the correct RNA nucleotides.
  Fact 2.9: The RNA copy is usually then used to make a matching protein sequence in a process called translation.
  Fact 2.10: Translation depends on the same interaction between RNA nucleotides.
  Fact 2.11: In an alternative fashion, a cell may simply copy its genetic information in a process called DNA replication.
  Fact 2.12: The details of these functions are covered in other articles.
  Fact 2.13: The focus of this text is on the interactions between DNA and other molecules that mediate the function of the genome.

Retrieved items:
<item 1>
DNA
`` Jump up ^ Miescher F ( 1871 ) . `` Ueber die chemische Zusammensetzung der Eiterzellen '' ( On the chemical composition of pus cells ) . Medicinisch -
chemische Untersuchungen ( in German ) . 4 : 441 -- 460 . Ich habe mich daher später mit meinen Versuchen an die ganzen Kerne gehalten , die Trennung der Körper
, die ich einstweilen ohne weiteres Präjudiz als lösliches und unlösliches Nuclein bezeichnen will , einem günstigeren Material überlassend . ( Therefore , in
my experiments I subsequently limited myself to the whole nucleus , leaving to a more favorable material the separation of the substances , that for the present
, without further prejudice , I will designate as soluble and insoluble nuclear material ( `` Nuclein '' ) Jump up ^ Dahm R ( January 2008 ) . `` Discovering
DNA : Friedrich Miescher and the early years of nucleic acid research '' . Human Genetics . 122 ( 6 ) : 565 -- 81 .
</item 1>

<item 2>
DNA
However , identification can be complicated if the scene is contaminated with DNA from several people . DNA profiling was developed in 1984 by British
geneticist Sir Alec Jeffreys , and first used in forensic science to convict Colin Pitchfork in the 1988 Enderby murders case . The development of forensic
science and the ability to now obtain genetic matching on minute samples of blood , skin , saliva , or hair has led to re-examining many cases . Evidence can
now be uncovered that was scientifically impossible at the time of the original examination . Combined with the removal of the double jeopardy law in some
places , this can allow cases to be reopened where prior trials have failed to produce sufficient evidence to convince a jury . People charged with serious
crimes may be required to provide a sample of DNA for matching purposes . The most obvious defense to DNA matches obtained forensically is to claim that
cross-contamination of evidence has occurred . This has resulted in meticulous strict handling procedures with new cases of serious crime . DNA profiling is
also used successfully to positively identify victims of mass casualty incidents , bodies or body parts in serious accidents , and individual victims in mass
war graves , via matching to family members .
</item 2>

<item 3>
DNA
In this way , the base on the old strand dictates which base appears on the new strand , and the cell ends up with a perfect copy of its DNA . Extracellular
nucleic acids Naked extracellular DNA ( eDNA ) , most of it released by cell death , is nearly ubiquitous in the environment . Its concentration in soil may be
as high as 2 μg / L , and its concentration in natural aquatic environments may be as high at 88 μg / L. Various possible functions have been proposed for eDNA
: it may be involved in horizontal gene transfer ; it may provide nutrients ; and it may act as a buffer to recruit or titrate ions or antibiotics .
Extracellular DNA acts as a functional extracellular matrix component in the biofilms of several bacterial species . It may act as a recognition factor to
regulate the attachment and dispersal of specific cell types in the biofilm ; it may contribute to biofilm formation ; and it may contribute to the biofilm 's
physical strength and resistance to biological stress . Cell - free fetal DNA is found in the blood of the mother , and can be sequenced to determine a great
deal of information about the developing fetus .
</item 3>

<item 4>
DNA
In contrast prokaryotes ( bacteria and archaea ) store their DNA only in the cytoplasm . Within the eukaryotic chromosomes , chromatin proteins such as histones
compact and organize DNA . These compact structures guide the interactions between DNA and other proteins , helping control which parts of the DNA are
transcribed . DNA was first isolated by Friedrich Miescher in 1869 . Its molecular structure was first identified by James Watson and Francis Crick at the
Cavendish Laboratory within the University of Cambridge in 1953 , whose model - building efforts were guided by X-ray diffraction data acquired by Raymond
Gosling , who was a post-graduate student of Rosalind Franklin . DNA is used by researchers as a molecular tool to explore physical laws and theories , such as
the ergodic theorem and the theory of elasticity . The unique material properties of DNA have made it an attractive molecule for material scientists and
engineers interested in micro - and nano - fabrication . Among notable advances in this field are DNA origami and DNA - based hybrid materials .
</item 4>

<item 5>
DNA
DNA profiling is also used in DNA paternity testing to determine if someone is the biological parent or grandparent of a child with the probability of parentage
is typically 99.99 % when the alleged parent is biologically related to the child . Normal DNA sequencing methods happen after birth , but there are new methods
to test paternity while a mother is still pregnant . DNA enzymes or catalytic DNA Further information : Deoxyribozyme Deoxyribozymes , also called DNAzymes or
catalytic DNA , are first discovered in 1994 . They are mostly single stranded DNA sequences isolated from a large pool of random DNA sequences through a
combinatorial approach called in vitro selection or systematic evolution of ligands by exponential enrichment ( SELEX ) . DNAzymes catalyze variety of chemical
reactions including RNA - DNA cleavage , RNA - DNA ligation , amino acids phosphorylation - dephosphorylation , carbon - carbon bond formation , and etc .
DNAzymes can enhance catalytic rate of chemical reactions up to 100,000,000,000-fold over the uncatalyzed reaction .
</item 5>

<item 6>
DNA
The DNA sequence may be aligned with other DNA sequences to identify homologous sequences and locate the specific mutations that make them distinct . These
techniques , especially multiple sequence alignment , are used in studying phylogenetic relationships and protein function . Data sets representing entire
genomes ' worth of DNA sequences , such as those produced by the Human Genome Project , are difficult to use without the annotations that identify the locations
of genes and regulatory elements on each chromosome . Regions of DNA sequence that have the characteristic patterns associated with protein - or RNA - coding
genes can be identified by gene finding algorithms , which allow researchers to predict the presence of particular gene products and their possible functions in
an organism even before they have been isolated experimentally . Entire genomes may also be compared , which can shed light on the evolutionary history of
particular organism and permit the examination of complex evolutionary events . DNA nanotechnology The DNA structure at left ( schematic shown ) will self -
assemble into the structure visualized by atomic force microscopy at right . DNA nanotechnology is the field that seeks to design nanoscale structures using the
molecular recognition properties of DNA molecules . Image from Strong , 2004 .
</item 6>

<item 7>
DNA
This can be used in studies ranging from ecological genetics to anthropology ; For example , DNA evidence is being used to try to identify the Ten Lost Tribes
of Israel . Information storage Main article : DNA digital data storage In a paper published in Nature in January 2013 , scientists from the European
Bioinformatics Institute and Agilent Technologies proposed a mechanism to use DNA 's ability to code information as a means of digital data storage . The group
was able to encode 739 kilobytes of data into DNA code , synthesize the actual DNA , then sequence the DNA and decode the information back to its original form
, with a reported 100 % accuracy . The encoded information consisted of text files and audio files . A prior experiment was published in August 2012 . It was
conducted by researchers at Harvard University , where the text of a 54,000 - word book was encoded in DNA . Moreover , in living cells , the storage can be
turned active by enzymes . Light - gated protein domains fused to DNA processing enzymes are suitable for that task in vitro . Fluorescent exonucleases can
transmit the output according to the nucleotide they have read .
</item 7>

<item 8>
DNA
PMID 9068179 . Jump up ^ Jeffreys AJ , Wilson V , Thein SL ( 1985 ) . `` Individual - specific ' fingerprints ' of human DNA '' . Nature . 316 ( 6023 ) : 76 --
9 . Bibcode : 1985Natur. 316 ... 76J . doi : 10.1038 / 316076a0 . PMID 2989708 . Jump up ^ Colin Pitchfork -- first murder conviction on DNA evidence also
clears the prime suspect Forensic Science Service Accessed 23 December 2006 Jump up ^ `` DNA Identification in Mass Fatality Incidents '' . National Institute
of Justice . September 2006 . Archived from the original on 12 November 2006 . Jump up ^ `` Paternity Blood Tests That Work Early in a Pregnancy '' New York
Times June 20 , 2012 Archived 24 June 2017 at the Wayback Machine . ^ Jump up to : Breaker RR , Joyce GF ( December 1994 ) . `` A DNA enzyme that cleaves RNA ''
. Chemistry & Biology .
</item 8>

<item 9>
DNA
Biological functions Location of eukaryote nuclear DNA within the chromosomes . DNA usually occurs as linear chromosomes in eukaryotes , and circular
chromosomes in prokaryotes . The set of chromosomes in a cell makes up its genome ; the human genome has approximately 3 billion base pairs of DNA arranged into
46 chromosomes . The information carried by DNA is held in the sequence of pieces of DNA called genes . Transmission of genetic information in genes is achieved
via complementary base pairing . For example , in transcription , when a cell uses the information in a gene , the DNA sequence is copied into a complementary
RNA sequence through the attraction between the DNA and the correct RNA nucleotides . Usually , this RNA copy is then used to make a matching protein sequence
in a process called translation , which depends on the same interaction between RNA nucleotides . In alternative fashion , a cell may simply copy its genetic
information in a process called DNA replication . The details of these functions are covered in other articles ; here the focus is on the interactions between
DNA and other molecules that mediate the function of the genome .
</item 9>

<item 10>
DNA
Modern biology and biochemistry make intensive use of these techniques in recombinant DNA technology . Recombinant DNA is a man - made DNA sequence that has
been assembled from other DNA sequences . They can be transformed into organisms in the form of plasmids or in the appropriate format , by using a viral vector
. The genetically modified organisms produced can be used to produce products such as recombinant proteins , used in medical research , or be grown in
agriculture . DNA profiling Further information : DNA profiling Forensic scientists can use DNA in blood , semen , skin , saliva or hair found at a crime scene
to identify a matching DNA of an individual , such as a perpetrator . This process is formally termed DNA profiling , but may also be called `` genetic
fingerprinting '' . In DNA profiling , the lengths of variable sections of repetitive DNA , such as short tandem repeats and minisatellites , are compared
between people . This method is usually an extremely reliable technique for identifying a matching DNA . However , identification can be complicated if the
scene is contaminated with DNA from several people .
</item 10>
=== END ITEM id=9aeadfcbc087932f ===

=== ITEM id=a68c49e0119dad88 ===
Gold sentences and facts:
Sentence 0: The Random House Tower, also known as the Park Imperial Apartments, is a 52-story mixed-use tower in New York City, United States, that is used as the headquarters of book publisher Random House and a luxury apartment complex.
  Fact 0.0: The Random House Tower is also known as the Park Imperial Apartments.
  Fact 0.1: The Random House Tower is a 52-story mixed-use tower.
  Fact 0.2: The Random House Tower is in New York City, United States.
  Fact 0.3: The Random House Tower is used as the headquarters of book publisher Random House.
  Fact 0.4: The Random House Tower is used as a luxury apartment complex.
Sentence 1:  It currently carries the Vornado Realty Trust corporate headquarters.
  Fact 1.0: The Random House Tower currently carries the Vornado Realty Trust corporate headquarters.

Retrieved items:
<item 1>
Rubin Schron
Other buildings he owns include the Monterey, a 521-unit rental multifamily building on Manhattan's Upper East Side; over the decades, Schron has also amassed a
portfolio of Mitchell-Lama apartment buildings whose values have been skyrocketing to record values, after reverting to market rates when government subsidies
expired.

 In 2007, he sold nearly 4,000 units of former Mitchell-Lama properties in five complexes in Harlem and on Roosevelt Island for $940 million.

 Schron, who practices Orthodox Judaism, has eight children and 50 grandchildren.

 He and his family have lived in the same single-family home in Brooklyn for many decades.
</item 1>

<item 2>
Villard (imprint)
Villard, also known as Villard Books, is a publishing imprint of Random House, one of the largest publishing companies in the world.

 It was founded in 1983.

 Villard began as an independent imprint of Random House and is currently a sub-imprint of Ballantine Books, itself an imprint of Random House.

 It was named after a Stanford White brownstone mansion on Madison Avenue that was the home of Random House for twenty years.
</item 2>

<item 3>
Standard Star Building
The Standard Star Building is a historic commercial structure located in the Downtown section of New Rochelle, Westchester County, New York.

 The building, designed by architect Lawrence J. Barnard, was completed in 1924 and is an architecturally significant example of the Italian Renaissance style
in New Rochelle.

 Although it has been altered, these changes occurred only on the Le Count Place façade and the interior of the building.

 The original Standard Star building exterior remains largely unchanged.

 It is further historically significant for its association with a long-published New Rochelle newspaper covering life in New Rochelle.
</item 3>

<item 4>
1 New York Plaza
1 New York Plaza is an office building in New York City's Financial District, built in 1969 at the intersection of South and Whitehall Streets.

 It is the southernmost of all Manhattan skyscrapers.
</item 4>

<item 5>
270 Park Avenue
270 Park Avenue (also known as the JPMorgan Chase Tower and formerly the Union Carbide Building) is a high-rise office building located in Midtown Manhattan,
New York City.

 It was designed by Natalie de Blois for Skidmore, Owings & Merrill.
</item 5>

<item 6>
Transportation Building
The Transportation Building is a 44-story office building located at 225 Broadway on the corner of Barclay Street in the Civic Center neighborhood of Lower
Manhattan in New York City.

 It also carries the address 2-4 Barclay Street.

 It was built in 1927 and was designed by the architecture firm of York & Sawyer, in the Renaissance Revival style, using setbacks common to skyscrapers built
after the adoption of the 1916 Zoning Resolution.

 It sits across Barclay Street from the Woolworth Building.
</item 6>

<item 7>
90 West Street
90 West Street (alternatively West Street Building) is a building in Lower Manhattan, New York City.

 It was designed by architect Cass Gilbert and structural engineer Gunvald Aus for the West Street Improvement Corporation.

 When completed in 1907, the building's Gothic styling and ornamentation served to emphasize its 23-story height, and foreshadowed Gilbert's later work on the
Woolworth Building.

 Originally built as an office building, the main tenant was the Delaware, Lackawanna and Western Railroad and the top floor was occupied by Garret's
Restaurant, which advertised itself as the "world's highest restaurant".
</item 7>

<item 8>
245 Park Avenue
245 Park Avenue (formerly American Tobacco Company Building, American Brands Building and Bear Stearns Building) is a 648-ft (198 m) tall skyscraper in New York
City, New York.

 It was completed in 1967 and has 48 floors (1.7 million square feet).

 Shreve, Lamb and Harmon designed the building.

 The Building Owners and Managers Association awarded the 2000/2001 Pinnacle Award to 245 Park Avenue.

 The site used to be occupied by the second Grand Central Palace exhibition hall, which was demolished in 1964 to make way for 245 Park Avenue.
</item 8>

<item 9>
Rubin Schron
Rubin Schron, who goes by Ruby, is a New York City real estate investor, landlord and the founder of Cammeby's International Group.

 He has a personal net worth of well over $10 billion, according to data company Real Capital Analytics.

 The portfolio of Cammeby's, which Schron founded in 1967, includes office buildings, market-rate and government-subsidized apartment complexes, nursing homes,
the 16-building complex in Sunset Park now known as Industry City, a stake in the bottom half of Woolworth Building and industrial properties scattered across
Long Island.

 In 2013, Schron made an unsolicited and unsuccessful offer to buy the Empire State Building for $2 billion, but he has not had problems closing many other
deals throughout his long career.

 In 2003, an investment group led by Schron paid $600 million for a portfolio of about 6,000 outer-borough apartments from Donald Trump.
</item 9>

<item 10>
HSBC Building (Hong Kong)
HSBC Main Building () is a headquarters building of The Hongkong and Shanghai Banking Corporation, which is today a wholly owned subsidiary of London-based HSBC
Holdings.

 It is located along the southern side of Statue Square near the location of the old City Hall, Hong Kong (built in 1869, demolished in 1933).

 The previous HSBC building was built in 1935 and pulled down to make way for the current building.

 The address remains as 1 Queen's Road Central (the north facing side of the building was served by Des Voeux Road, which was seashore, making Queen's Road was
the main entrance, in contrast to modern day that usually accessed the bank from Des Voeux Road).

 The building can be reached from Exit K of Central MTR Station and facing Statue Square.
</item 10>

<item 11>
Hotel Kenmore Hall
Hotel Kenmore Hall is a 22-story single room occupancy hotel located at 145 East 23rd Street in the Gramercy section of Manhattan, designed by architect Maurice
Deutsch and constructed in 1927.

 Author Nathanael West lived and worked at the hotel as a night manager in the early years after the hotel opened; one of West's real-life experiences at the
hotel inspired the incident between Romola Martin and Homer Simpson that would later appear in "The Day of the Locust" (1939).

 West allowed friends like Edmund Wilson, Erskine Caldwell, S. J. Perelman and Maxwell Bodenheim free room and meals.

 Dashiell Hammett finished "The Maltese Falcon" here
</item 11>

<item 12>
383 Madison Avenue
383 Madison Avenue is an office building owned and occupied by JP Morgan Chase in New York City on a full block bound by Madison Avenue and Vanderbilt Avenue
between East 46th and 47th Streets.

 Formerly known as the Bear Stearns Building, it housed the world headquarters of the now-defunct Bear Stearns from the building's completion until Bear's
collapse and sale to JPMorgan Chase in 2008.

 The building now houses the New York offices for J.P. Morgan's investment banking division, which formerly occupied 277 Park Avenue.

 Both 383 Madison and 277 Park are adjacent to JPMorgan Chase's world headquarters at 270 Park Avenue.
</item 12>

<item 13>
888 7th Avenue
888 7th Avenue is a 628 ft (191m) tall modern-style office skyscraper in Midtown Manhattan which was completed in 1969 and has 46 floors.

 Emery Roth & Sons designed the building, which is tied with Central Park Place for the 65th tallest building in New York City.

 It currently carries the Vornado Realty Trust corporate headquarters.

 Previously known as the Arlen Building, its namesake being the company responsible for its construction, Arlen Realty & Development Corporation.

 The Red Eye Grill is located in the building at street level.
</item 13>

<item 14>
Random House Tower
The Random House Tower, also known as the Park Imperial Apartments, is a 52-story mixed-use tower in New York City, United States, that is used as the
headquarters of book publisher Random House and a luxury apartment complex.

 The book publisher entrance is on Broadway and goes up to 27 floors, while the apartment complex entrance is on West 56th Street.
</item 14>

<item 15>
Woolworth Building
The Woolworth Building, at 233 Broadway, Manhattan, New York City, designed by architect Cass Gilbert and constructed between 1910 and 1912, is an early US
skyscraper.

 The original site for the building was purchased by F. W. Woolworth and his real estate agent Edward J. Hogan by April 15, 1910, from the Trenor Luther Park
Estate and other owners for $1.65 million.

 By January 18, 1911, Woolworth and Hogan had acquired the final site for the project, totaling $4.5 million.

 More than a century after its construction, it remains, at 241.4 m , one of the 100 tallest buildings in the United States as well as one of the 30 tallest
buildings in New York City.

 It has been a National Historic Landmark since 1966, and a New York City landmark since 1983.
</item 15>

<item 16>
655 Park Avenue
655 Park Avenue is a Georgian-style co-op residential building on Manhattan's Upper East Side, located on Park Avenue between 67th Street and 68th Street,
adjacent to the Park Avenue Armory.

 It was developed in 1924 by Dwight P. Robinson & Company.

 The building at 655 Park Avenue was designed by architects James Edwin Ruthven Carpenter, Jr., often referred to by the initials "J.E.R. Carpenter", and Mott
B. Schmidt.

 Carpenter is considered the leading architect for luxury residential high-rise buildings in New York City in the early 1900s, while Schmidt is known for his
buildings in the American Georgian Classical style, including Sutton Place and houses for New York City's society figures and business elite.
</item 16>

<item 17>
200 West Street
200 West Street is the global headquarters of the Goldman Sachs investment banking firm.

 The building is a 749 ft , 44-story building located on West Street, between Vesey and Murray Streets in Lower Manhattan.

 It is adjacent to the World Financial Center and the Conrad Hotel, the Verizon Building to the east across West Street, and diagonally opposite the World Trade
Center.

 It is the only office building in Battery Park City north of the World Financial Center.
</item 17>

<item 18>
Park Avenue House
The Park Avenue House is a high rise residential building located at 2305 Park Avenue in the Park Avenue Historic District in Downtown Detroit, Michigan.

 It was listed on the National Register of Historic Places in 1996.

 It should not be confused with the nearby Park Avenue Hotel, which was demolished in 2015.
</item 18>

<item 19>
MiMA (building)
MiMA, which stands for "Middle of Manhattan", is a mixed-use building located at 450 West 42nd Street between Dyer and 10th Avenues in the Hell's Kitchen
neighborhood of Manhattan, New York City.

 Ground was broken in 2007 and topping out occurred in early August 2010.

 It was designed by the Miami-based architecture firm of Arquitectonica, and has 43 floors of luxury rentals on floors 7 to 50, twelve floors of condominiums on
floors 51 to 63, and a Yotel hotel on the lower levels.

 The building's height is 204 meters (670 feet).
</item 19>

<item 20>
Robert B. Atwood Building
The Robert B. Atwood Building is an office building located at 550 West 7th Avenue in Downtown Anchorage, Alaska.

 The building houses government offices for the State of Alaska.

 Standing at 20 stories and 81 m (265 ft), it is the second-tallest building in Alaska.

 The building was formerly known as the "Bank of America Center".

 Together with the slightly taller Conoco-Phillips Building, the skyscraper defines Anchorage's skyline.
</item 20>
=== END ITEM id=a68c49e0119dad88 ===
