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

This file has 2 items.

=== ITEM id=f460f07f4498a200 ===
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
The individual epithelial cells also have finger - like projections known as microvilli . The functions of the plicae circulares , the villi , and the
microvilli are to increase the amount of surface area available for the absorption of nutrients , and to limit the loss of said nutrients to intestinal fauna .
Each villus has a network of capillaries and fine lymphatic vessels called lacteals close to its surface . The epithelial cells of the villi transport nutrients
from the lumen of the intestine into these capillaries ( amino acids and carbohydrates ) and lacteals ( lipids ) . The absorbed substances are transported via
the blood vessels to different organs of the body where they are used to build complex substances such as the proteins required by our body . The material that
remains undigested and unabsorbed passes into the large intestine . Absorption of the majority of nutrients takes place in the jejunum , with the following
notable exceptions : Iron is absorbed in the duodenum . Vitamin B12 and bile salts are absorbed in the terminal ileum . Water is absorbed by osmosis and lipids
by passive diffusion throughout the small intestine .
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
Cystic duct Common bile duct Ampulla of Vater Sphincter of Oddi Cells Cholecystocyte Pancreas Gross Tail Body Neck Head ( Uncinate process ) Ducts main
accessory Microanatomy Pancreatic islets Centroacinar cell Stellate cell Physiology of the gastrointestinal system GI tract Upper Exocrine Chief cells
Pepsinogen Parietal cells Gastric acid Intrinsic factor Foveolar cells HCO Mucus Goblet cells Mucus Processes Swallowing Vomiting Fluids Saliva Gastric acid
Lower Enteric nervous system Submucous plexus Myenteric plexus Endocrine / paracrine G cells gastrin D cells somatostatin ECL cells Histamine enterogastrone : I
cells CCK K cells GIP S cells secretin Enteroendocrine cells Enterochromaffin cell APUD cell Fluids Intestinal juice Processes Segmentation contractions
Migrating motor complex Borborygmus Defecation Either / both Processes Peristalsis ( Interstitial cell of Cajal Basal electrical rhythm ) Gastrocolic reflex
Digestion Enterocyte Accessory Fluids Bile Pancreatic juice Processes
</item 3>

<item 4>
Human digestive system
Most of the digestion of food takes place in the small intestine . Water and some minerals are reabsorbed back into the blood in the colon of the large
intestine . The waste products of digestion ( feces ) are defecated from the anus via the rectum . Contents ( hide ) 1 Components 1.1 Mouth 1.1. 1 Salivary
glands 1.1. 1.1 Saliva 1.1. 2 Tongue 1.1. 2.1 Taste 1.1. 3 Teeth 1.1. 4 Epiglottis 1.2 Pharynx 1.3 Esophagus 1.4 Diaphragm 1.5 Stomach 1.6 Spleen 1.7 Liver 1.7.
1 Bile 1.7. 2 Gallbladder 1.8 Pancreas 1.9 Lower gastrointestinal tract 1.9. 1 Small intestine 1.9. 2 Cecum 1.9.
</item 4>

<item 5>
Human digestive system
Vitamin B12 ( cobalamin ) , is carried to , and through the stomach , bound to a glycoprotein secreted by the salivary glands - transcobalamin I also called
haptocorrin , which protects the acid - sensitive vitamin from the acidic stomach contents . Once in the more neutral duodenum , pancreatic enzymes break down
the protective glycoprotein . The freed vitamin B12 then binds to intrinsic factor which is then absorbed by the enterocytes in the ileum . The stomach is a
distensible organ and can normally expand to hold about one litre of food . This expansion is enabled by a series of gastric folds in the inner walls of the
stomach . The stomach of a newborn baby will only be able to expand to retain about 30 ml . Spleen ( edit ) Main article : Spleen The spleen breaks down both
red and white blood cells that are spent . This is why it is sometimes known as the ' graveyard of red blood cells ' . A product of this digestion is the
pigment bilirubin , which is sent to the liver and secreted in the bile .
</item 5>

<item 6>
Human digestive system
system primary Bone marrow Thymus secondary Spleen Lymph node CNS equivalent Glymphatic system Nervous system Brain Spinal cord Nerve Sensory system Ear Eye
Integumentary system Skin Subcutaneous tissue Breast Mammary gland Immune system Myeloid Myeloid immune system Lymphoid Lymphoid immune system Respiratory
system Upper Nose Nasopharynx Larynx Lower Trachea Bronchus Lung Digestive system Mouth Salivary gland Tongue upper GI Oropharynx Laryngopharynx Esophagus
Stomach lower GI Small intestine Appendix Colon Rectum Anus accessory Liver Biliary tract Pancreas Urinary system Genitourinary system Kidney Ureter Bladder
Urethra Reproductive system Female Uterus Vagina Vulva Ovary Placenta Male Scrotum Penis Prostate Testicle Seminal vesicle Endocrine system Pituitary Pineal
Thyroid Parathyroid Adrenal Islets of Langerhans Medicine portal Metabolism portal Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Human_digestive_system&oldid=838545362 '' Categories : Organ systems Digestive system Metabolism
</item 6>

<item 7>
Human digestive system
This breaks down fats to some degree though is not as efficient as the pancreatic lipase . The pylorus , the lowest section of the stomach which attaches to the
duodenum via the pyloric canal , contains countless glands which secrete digestive enzymes including gastrin . After an hour or two , a thick semi-liquid called
chyme is produced . When the pyloric sphincter , or valve opens , chyme enters the duodenum where it mixes further with digestive enzymes from the pancreas ,
and then passes through the small intestine , where digestion continues . When the chyme is fully digested , it is absorbed into the blood . 95 % of absorption
of nutrients occurs in the small intestine . Water and minerals are reabsorbed back into the blood in the colon of the large intestine , where the environment
is slightly acidic . Some vitamins , such as biotin and vitamin K produced by bacteria in the gut flora of the colon are also absorbed . The parietal cells in
the fundus of the stomach , produce a glycoprotein called intrinsic factor which is essential for the absorption of vitamin B12 .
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
Water is absorbed by osmosis and lipids by passive diffusion throughout the small intestine . Sodium bicarbonate is absorbed by active transport and glucose and
amino acid co-transport Fructose is absorbed by facilitated diffusion . Immunological ( edit ) The small intestine supports the body 's immune system . The
presence of gut flora appears to contribute positively to the host 's immune system . Peyer 's patches , located within the ileum of the small intestine , are
an important part of the digestive tract 's local immune system . They are part of the lymphatic system , and provide a site for antigens from potentially
harmful bacteria or other microorganisms in the digestive tract to be sampled , and subsequently presented to the immune system . Gene and protein expression (
edit ) Further information : Bioinformatics § Gene and protein expression About 20,000 protein coding genes are expressed in human cells and 70 % of these genes
are expressed in the normal duodenum . Some 300 of these genes are more specifically expressed in the duodenum with very few genes expressed only in the small
intestine .
</item 9>

<item 10>
Small intestine
This is because the cellulose is made out of beta - glucose , making the inter-monosaccharidal bindings different from the ones present in starch , which
consists of alpha - glucose . Humans lack the enzyme for splitting the beta - glucose - bonds , something reserved for herbivores and bacteria from the large
intestine . Absorption ( edit ) Digested food is now able to pass into the blood vessels in the wall of the intestine through either diffusion or active
transport . The small intestine is the site where most of the nutrients from ingested food are absorbed . The inner wall , or mucosa , of the small intestine is
lined with simple columnar epithelial tissue . Structurally , the mucosa is covered in wrinkles or folds called plicae circulares , which are considered
permanent features in the wall of the organ . They are distinct from rugae which are considered non-permanent or temporary allowing for distention and
contraction . From the plicae circulares project microscopic finger - like pieces of tissue called villi ( Latin for `` shaggy hair '' ) . The individual
epithelial cells also have finger - like projections known as microvilli .
</item 10>

<item 11>
Human digestive system
1 Small intestine 1.9. 2 Cecum 1.9. 3 Large intestine 2 Blood supply 3 Nerve supply 4 Development 5 Clinical significance 5.1 In pregnancy 6 See also 7
References Components ( edit ) Historical depiction of the digestive system , 17th century Persia There are several organs and other components involved in the
digestion of food . The organs known as the accessory digestive glands are the liver , gall bladder and pancreas . Other components include the mouth , salivary
glands , tongue , teeth and epiglottis . The largest structure of the digestive system is the gastrointestinal tract ( GI tract ) . This starts at the mouth and
ends at the anus , covering a distance of about nine ( 9 ) metres . The largest part of the GI tract is the colon or large intestine . Water is absorbed here
and the remaining waste matter is stored prior to defecation . Most of the digestion of food takes place in the small intestine . A major digestive organ is the
stomach . Within its mucosa are millions of embedded gastric glands . Their secretions are vital to the functioning of the organ .
</item 11>

<item 12>
Human digestive system
Chyle is then transported through the lymphatic system to the rest of the body . The suspensory muscle marks the end of the duodenum and the division between
the upper gastrointestinal tract and the lower GI tract . The digestive tract continues as the jejunum which continues as the ileum . The jejunum , the
midsection of the small intestine contains circular folds , flaps of doubled mucosal membrane which partially encircle and sometimes completely encircle the
lumen of the intestine . These folds together with villi serve to increase the surface area of the jejunum enabling an increased absorption of digested sugars ,
amino acids and fatty acids into the bloodstream . The circular folds also slow the passage of food giving more time for nutrients to be absorbed . The last
part of the small intestine is the ileum . This also contains villi and vitamin B12 ; bile acids and any residue nutrients are absorbed here . When the chyme is
exhausted of its nutrients the remaining waste material changes into the semi-solids called feces , which pass to the large intestine , where bacteria in the
gut flora further break down residual proteins and starches .
</item 12>

<item 13>
Human digestive system
Due to the high volume of food that is passed over time , this membrane is continuously renewed . An illustration of the digestive system in an adult .
Diaphragm ( edit ) The diaphragm is an important part of the body 's digestive system . The muscular diaphragm separates the thoracic cavity from the abdominal
cavity where most of the digestive organs are located . The suspensory muscle attaches the ascending duodenum to the diaphragm . This muscle is thought to be of
help in the digestive system in that its attachment offers a wider angle to the duodenojejunal flexure for the easier passage of digesting material . The
diaphragm also attaches to , and anchors the liver at its bare area . The esophagus enters the abdomen through a hole in the diaphragm at the level of T10 .
Stomach ( edit ) Main article : Stomach Areas of the stomach The stomach is a major organ of the gastrointestinal tract and digestive system . It is a
consistently J - shaped organ joined to the esophagus at its upper end and to the duodenum at its lower end .
</item 13>

<item 14>
Human digestive system
In the duodenum , pancreatic lipase is secreted together with a co-enzyme , colipase to further digest the fat content of the chyme . From this breakdown ,
smaller particles of emulsified fats called chylomicrons are produced . There are also digestive cells called enterocytes lining the intestines ( the majority
being in the small intestine ) . They are unusual cells in that they have villi on their surface which in turn have innumerable microvilli on their surface .
All these villi make for a greater surface area , not only for the absorption of chyme but also for its further digestion by large numbers of digestive enzymes
present on the microvilli . The chylomicrons are small enough to pass through the enterocyte villi and into their lymph capillaries called lacteals . A milky
fluid called chyle , consisting mainly of the emulsified fats of the chylomicrons , results from the absorbed mix with the lymph in the lacteals . Chyle is then
transported through the lymphatic system to the rest of the body .
</item 14>

<item 15>
Human digestive system
Cecum ( edit ) Cecum and beginning of ascending colon The cecum is a pouch marking the division between the small intestine and the large intestine . The cecum
receives chyme from the last part of the small intestine , the ileum , and connects to the ascending colon of the large intestine . At this junction there is a
sphincter or valve , the ileocecal valve which slows the passage of chyme from the ileum , allowing further digestion . It is also the site of the appendix
attachment . Large intestine ( edit ) In the large intestine , the passage of the digesting food in the colon is a lot slower , taking from 12 to 50 hours until
it is removed by defecation . The colon mainly serves as a site for the fermentation of digestible matter by the gut flora . The time taken varies considerably
between individuals . The remaining semi-solid waste is termed feces and is removed by the coordinated contractions of the intestinal walls , termed peristalsis
, which propels the excreta forward to reach the rectum and exit via defecation from the anus .
</item 15>

<item 16>
Human digestive system
These are then absorbed by villi on the intestinal wall . If fats are not absorbed in this way in the small intestine problems can arise later in the large
intestine which is not equipped to absorb fats . Bile also helps in the absorption of vitamin K from the diet . Bile is collected and delivered through the
common hepatic duct . This duct joins with the cystic duct to connect in a common bile duct with the gallbladder . Bile is stored in the gallbladder for release
when food is discharged into the duodenum and also after a few hours . Gallbladder ( edit ) The gallbladder is a hollow part of the biliary tract that sits just
beneath the liver , with the gallbladder body resting in a small depression . It is a small organ where the bile produced by the liver is stored , before being
released into the small intestine . Bile flows from the liver through the bile ducts and into the gall bladder for storage . The bile is released in response to
cholecystokinin ( CCK ) a peptide hormone released from the duodenum .
</item 16>

<item 17>
Human digestive system
Human digestive system - wikipedia Human digestive system This is the latest accepted revision , reviewed on 27 April 2018 . Jump to : navigation , search See
also gastrointestinal tract . `` Digestive system '' and `` alimentary system '' redirect here . For digestive systems of non-human animals , see Digestion .
Human digestive system Human digestive system Details Identifiers Latin Systema digestorium MeSH D004064 TA A05. 0.00. 000 FMA 7152 Anatomical terminology (
edit on Wikidata ) The human digestive system consists of the gastrointestinal tract plus the accessory organs of digestion ( the tongue , salivary glands ,
pancreas , liver , and gallbladder ) . In this system , the process of digestion has many stages , the first of which starts in the mouth . Digestion involves
the breakdown of food into smaller and smaller components , until they can be absorbed and assimilated into the body . Chewing , in which food is mixed with
saliva begins the process of digestion . This produces a bolus which can be swallowed down the esophagus and into the stomach .
</item 17>

<item 18>
Small intestine
This occurs because the lipase is water - soluble but the fatty triglycerides are hydrophobic and tend to orient towards each other and away from the watery
intestinal surroundings . The bile salts emulsify the triglycerides in the watery surroundings until the lipase can break them into the smaller components that
are able to enter the villi for absorption . Some carbohydrates are degraded into simple sugars , or monosaccharides ( e.g. , glucose ) . Pancreatic amylase
breaks down some carbohydrates ( notably starch ) into oligosaccharides . Other carbohydrates pass undigested into the large intestine and further handling by
intestinal bacteria . Brush border enzymes take over from there . The most important brush border enzymes are dextrinase and glucoamylase , which further break
down oligosaccharides . Other brush border enzymes are maltase , sucrase and lactase . Lactase is absent in some adult humans and , for them , lactose , like
most poly - saccharides , is not digested in the small intestine . Some carbohydrates , such as cellulose , are not digested at all , despite being made of
multiple glucose units .
</item 18>

<item 19>
Human digestive system
The mucus component lubricates the walls of the intestine . When the digested food particles are reduced enough in size and composition , they can be absorbed
by the intestinal wall and carried to the bloodstream . The first receptacle for this chyme is the duodenal bulb . From here it passes into the first of the
three sections of the small intestine , the duodenum . ( The next section is the jejunum and the third is the ileum ) . The duodenum is the first and shortest
section of the small intestine . It is a hollow , jointed C - shaped tube connecting the stomach to the jejunum . It starts at the duodenal bulb and ends at the
suspensory muscle of duodenum . The attachment of the suspensory muscle to the diaphragm is thought to help the passage of food by making a wider angle at its
attachment . Most food digestion takes place in the small intestine . Segmentation contractions act to mix and move the chyme more slowly in the small intestine
allowing more time for absorption ( and these continue in the large intestine ) .
</item 19>

<item 20>
Human digestive system
The large intestine includes the rectum and anal canal . Small intestine ( edit ) Lower GI tract - 3 ) Small intestine ; 5 ) Cecum ; 6 ) Large intestine
Duodenum Food starts to arrive in the small intestine one hour after it is eaten , and after two hours the stomach has emptied . Until this time the food is
termed a bolus . It then becomes the partially digested semi-liquid termed chyme . In the small intestine , the pH becomes crucial ; it needs to be finely
balanced in order to activate digestive enzymes . The chyme is very acidic , with a low pH , having been released from the stomach and needs to be made much
more alkaline . This is achieved in the duodenum by the addition of bile from the gall bladder combined with the bicarbonate secretions from the pancreatic duct
and also from secretions of bicarbonate - rich mucus from duodenal glands known as Brunner 's glands . The chyme arrives in the intestines having been released
from the stomach through the opening of the pyloric sphincter . The resulting alkaline fluid mix neutralises the gastric acid which would damage the lining of
the intestine .
</item 20>
=== END ITEM id=f460f07f4498a200 ===

=== ITEM id=7e422170c0bf34b9 ===
Gold sentences and facts:
Sentence 0: Windows Defender , officially called Windows Defender Antivirus in Windows 10 Creators Update , is an anti-malware component of Microsoft Windows.It was first released as a free antispyware program download for Windows XP , shipped with Windows Vista and Windows 7 and made into a full antivirus program replacing Microsoft Security Essentials as part of Windows 8 and later versions .
  Fact 0.0: Windows Defender is an anti-malware component of Microsoft Windows.
  Fact 0.1: Windows Defender is officially called Windows Defender Antivirus in Windows 10 Creators Update.
  Fact 0.2: Windows Defender was first released as a free antispyware program download for Windows XP.
  Fact 0.3: Windows Defender shipped with Windows Vista.
  Fact 0.4: Windows Defender shipped with Windows 7.
  Fact 0.5: Windows Defender was made into a full antivirus program as part of Windows 8 and later versions.
  Fact 0.6: Windows Defender replaced Microsoft Security Essentials as part of Windows 8 and later versions.

Retrieved items:
<item 1>
Windows Defender
Windows Defender ( Beta 2 ) was released on February 13 , 2006 . It featured the program 's new name and a significant user interface redesign . The core engine
was rewritten in C++ , unlike the original GIANT - developed one , which was written in Visual Basic . This improved the application 's performance . Also ,
since beta 2 , the program works as a Windows service , unlike earlier releases , which enables the application to protect the computer even when a user is not
logged on . Beta 2 also requires Windows Genuine Advantage validation . However , Windows Defender ( Beta 2 ) did not contain some of the tools found in
Microsoft AntiSpyware ( Beta 1 ) ; Microsoft removed the System Inoculation , Secure Shredder and System Explorer tools found in MSAS ( Beta 1 ) as well as the
Tracks Eraser tool , which allowed users to easily delete many different types of temporary files related to Internet Explorer 6 , including HTTP cookies , web
cache , and Windows Media Player playback history . Microsoft later released German and Japanese versions of Windows Defender ( Beta 2 ) . General availability
( edit ) On October 24 , 2006 , Microsoft released Windows Defender .
</item 1>

<item 2>
Windows Defender
The same update introduced a new flat logo . History ( edit ) Beta ( edit ) Microsoft AntiSpyware Beta 1 ( Version 1.0. 701 ) Windows Defender is based on GIANT
AntiSpyware , which was originally developed by GIANT Company Software , Inc . The company 's acquisition was announced by Microsoft on December 16 , 2004 .
While the original GIANT AntiSpyware supported older Windows versions , support for the Windows 9x line of operating systems was later dropped . The first beta
version of Microsoft AntiSpyware was released on January 6 , 2005 and was basically a repackaged GIANT AntiSpyware . More builds were released in 2005 , with
the last Beta 1 refresh released on November 21 , 2005 . At the 2005 RSA Security conference , Chief Software Architect and co-founder of Microsoft , Bill Gates
, announced that Windows Defender ( which was known as Microsoft AntiSpyware prior to November 4 , 2005 ) would be made available free of charge to all validly
licensed Windows 2000 , Windows XP , and Windows Server 2003 users to help secure their systems against the increasing malware threat .
</item 2>

<item 3>
Windows Defender
For Windows Windows Firewall ( 2001 ) Baseline Security Analyzer ( 2004 ) Malicious Software Removal Tool ( 2005 ) Windows Defender ( 2006 ) Microsoft
SmartScreen ( 2006 ) Microsoft Security Essentials ( 2009 ) Microsoft Safety Scanner ( 2011 ) For Windows Server Exchange Online Protection ( 2007 ) System
Center Data Protection Manager ( 2007 ) Identity Manager ( 2010 ) Discontinued MSAV ( 1993 ) Threat Management Gateway ( 1997 ) OneCare Safety Scanner ( 2006 )
Unified Access Gateway ( 2007 ) Windows Live OneCare ( 2006 ) RootkitRevealer ( 2006 ) Related topics Data Execution Prevention Kernel Patch Protection
Mandatory Integrity Control MS Antivirus ( malware ) User Account Control Computer security portal Microsoft portal Software portal Microsoft Windows components
Management tools App Installer Command Prompt Control Panel Applets Device Manager Disk Cleanup Disk Defragmenter Driver Verifier Event Viewer IExpress
Management Console Netsh Performance Monitor Recovery Console Resource Monitor Settings Sysprep System Configuration System File Checker System Information
System Policy Editor System Restore Task Manager Windows Error Reporting Windows Ink Windows Installer PowerShell Windows Update Windows Insider WinRE WMI Apps
Alarms & Clock Calculator Calendar Camera Character Map Cortana Edge
</item 3>

<item 4>
Windows Defender
Initially , its `` Settings '' dialog box was replaced by dedicated page in the Settings app . In Windows 10 Creators Update , Windows Defender is renamed
Windows Defender Antivirus to distinguish it from Windows Defender Security Center . The latter has become the default avenue to interface with Windows Defender
. While there is no shortcut on the Start menu for Windows Defender 's native client , it can still run . Advanced features ( edit ) Windows Defender
successfully blocks the EICAR test file Real - time protection In the Windows Defender options , the user can configure real - time protection options . Browser
integration Integration with Internet Explorer and Microsoft Edge enables files to be scanned as they are downloaded to detect malicious software inadvertently
downloaded . Although it does not integrate with non-Microsoft web browsers , Windows Defender scans for malicious downloaded files as part of its real - time
protection . Windows 10 's Anniversary Update introduced Limited Periodic Scanning , which optionally allows Windows Defender to scan a system periodically if
another antivirus app is installed . It also introduced Block at First Sight , which uses machine learning to predict whether a file is malicious . Windows
Vista - specific functionality ( edit ) Windows Defender had additional functionality in Windows Vista which was removed in subsequent versions of Windows .
</item 4>

<item 5>
Windows Defender
wikipedia.org/w/index.php?title=Windows_Defender&oldid=818651625 '' Categories : Microsoft software Microsoft Windows security technology Windows - only
freeware Spyware removal Windows components 2006 software Windows security software Hidden categories : CS1 German - language sources ( de ) CS1 Japanese -
language sources ( ja ) Articles needing additional references from July 2009 All articles needing additional references Talk Search Contents About Wikipedia
Čeština Dansk Deutsch Ελληνικά Español فارسی Français 한국어 Bahasa Indonesia Italiano עברית Bahasa Melayu Nederlands 日本 語 Norsk Polski Português Română Русский
සිංහල Simple English Suomi Svenska Tagalog தமிழ் ไทย Türkçe Українська Tiếng Việt 中文 Edit links This page was last edited on 4 January 2018 , at 20 : 09 . Text
is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 5>

<item 6>
Windows Defender
Windows Defender - wikipedia Windows Defender Jump to : navigation , search Not to be confused with Windows Defender Security Center . This article needs
additional citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and
removed . ( July 2009 ) ( Learn how and when to remove this template message ) Windows Defender A component of Microsoft Windows Windows Defender Antivirus , as
appears in the Windows 10 Creators Update Details Type Antivirus software on Windows 8 and later ; formerly spyware removal software Included with Windows Vista
and later , Windows Server 2016 Also available for Windows XP and Windows Server 2003 Support status Same as the version of Windows with which it is integrated
Related components Microsoft Security Essentials Windows Defender Security Center Windows Defender , officially called Windows Defender Antivirus in Windows 10
Creators Update , is an anti-malware component of Microsoft Windows.It was first released as a free antispyware program download for Windows XP , shipped with
Windows Vista and Windows 7 and made into a full antivirus program replacing Microsoft Security Essentials as part of Windows 8 and later versions .
</item 6>

<item 7>
Windows Defender
General availability ( edit ) On October 24 , 2006 , Microsoft released Windows Defender . It supports Windows XP and Windows Server 2003 ; however , unlike the
betas , it does not run on Windows 2000 . Conversion to antivirus ( edit ) Windows Defender was released with Windows Vista and Windows 7 , serving as their
built - in antispyware component . In Windows Vista and Windows 7 , Windows Defender was superseded by Microsoft Security Essentials , an antivirus product from
Microsoft which provided protection against a wider range of malware . Upon installation , Microsoft Security Essentials disabled and replaced Windows Defender
. In Windows 8 , Microsoft upgraded Windows Defender into an antivirus program very similar to Microsoft Security Essentials for Windows 7 and using the same
virus definition updates . MSE itself does not run on Windows versions beyond 7 . In Windows 8 and Windows 10 , Windows Defender is on by default . It switches
itself off upon installation of a third party anti-virus package . Starting with Windows 10 , Microsoft began to transfer the control of Windows Defender out of
its native client . Initially , its `` Settings '' dialog box was replaced by dedicated page in the Settings app .
</item 7>

<item 8>
Windows Defender
`` Windows Defender Beta 2 Review : Paul Thurrott 's SuperSite for Windows '' . SuperSite for Windows . Retrieved 26 November 2013 . Jump up ^ `` Windows
Defender : Startseite '' ( in German ) . Microsoft Corporation . Archived from the original on 30 January 2009 . Retrieved 8 May 2011 . Jump up ^ `` マイクロソフト
セキュリティ At Home '' ( in Japanese ) . Microsoft Corporation . Archived from the original on 18 January 2010 . Retrieved 8 May 2011 . Jump up ^ Thurrott , Paul (
24 October 2006 ) . `` Finally , Microsoft Ships Windows Defender '' . Windows IT Pro . Retrieved 8 May 2011 . Jump up ^ Thurrott , Paul ( 18 June 2009 ) . ``
Microsoft Security Essentials Public Beta '' . Paul Thurrott 's SuperSite for Windows . Retrieved 8 May 2011 . Jump up ^ Hau , Kevin ( 23 June 2009 ) .
</item 8>

<item 9>
Windows Defender
Softpedia . SoftNews . Jump up ^ Williams , Wayne ( 24 August 2017 ) . `` How to get the classic Windows Defender back on Windows 10 Creators Update '' .
BetaNews . Jump up ^ http://www.windowscentral.com/whats-new-windows-defender-windows-10-anniversary-update Jump up ^
http://betanews.com/2016/11/18/windows-10-block-at-first-sight-protection-in-windows-defender/ Jump up ^ `` Using Software Explorer in Windows Defender '' .
Support . Microsoft . Archived from the original on October 14 , 2009 . Retrieved April 26 , 2017 . Jump up ^ O'Reilly , Dennis ( April 22 , 2008 ) . ``
Software Explorer keeps unneeded apps from auto - starting '' . CNET . CBS Interactive . Retrieved May 9 , 2015 . Jump up ^ Thurrott , Paul ( October 6 , 2010 )
. `` Windows 7 Annoyances '' . Supersite for Windows . Penton . Retrieved May 9 , 2015 .
</item 9>

<item 10>
Windows Defender
The first and last categories carry a link to learn more about the particular item , and the second category invites users to submit the program to Microsoft
SpyNet for analysis by community members . The Software Explorer feature has been removed from Windows Defender in Windows 7 . Notification of startup programs
that run as an administrator Windows Defender in Windows Vista automatically blocks all startup items that require administrator privileges to run ( this is
considered suspicious behavior for a startup item ) . This automatic blocking is related to the User Account Control functionality in Windows Vista , and
requires users to manually run each of these startup items each time they log in if they desire the item to run at startup . User interface In Windows Vista ,
it is possible to close the window and have the program run in the system tray while a scan is running . However , in Windows 7 , this functionality was removed
and the window must remain open while a scan is running . Windows Defender offline ( edit ) Windows Defender Offline ( formerly known as Standalone System
Sweeper Beta ) is a bootable standalone antimalware program that runs from a bootable disk and is designed to scan infected systems while their operating
systems are offline .
</item 10>

<item 11>
Windows Defender
Since Windows 10 Anniversary Update , offline functionality is integrated into the regular Windows Defender program . Mitigated Security vulnerability ( edit )
On 5 May 2017 , Tavis Ormandy , a vulnerability researcher for Google , discovered a security vulnerability in the JavaScript analysis module ( NScript ) of
Microsoft Antimalware Engine ( MsMpEngine ) that impacted Windows Defender , Microsoft Security Essentials and System Center Endpoint Protection . By 8 May 2017
, Microsoft had released a patch to all affected systems . Ars Technica commended Microsoft for its unprecedented patching speed and said that the disaster had
been averted . See also ( edit ) Security and safety features new to Windows Vista References ( edit ) Jump up ^ `` Windows Defender '' . Download Center .
Microsoft . 23 May 2007 . Archived from the original on 29 April 2012 . ^ Jump up to : `` What is Windows Defender ? '' . Computer Hope . Retrieved 31 December
2017 . Jump up ^ Shultz , Greg . `` Windows Defender : Past , present , and future '' . Retrieved 13 June 2017 .
</item 11>

<item 12>
Windows Defender
Contents ( hide ) 1 Basic features 2 History 2.1 Beta 2.2 General availability 2.3 Conversion to antivirus 3 Advanced features 4 Windows Vista - specific
functionality 5 Windows Defender Offline 6 Mitigated security vulnerability 7 See also 8 References 9 External links Basic features ( edit ) Before Windows 8 ,
Windows Defender protected against spyware . It included a number of real - time security agents that monitored several common areas of Windows for changes
which might have been caused by spyware . It also included the ability to easily remove installed ActiveX software. Windows Defender featured integrated support
for Microsoft SpyNet that allows users to report to Microsoft what they consider to be spyware , and what applications and device drivers they allow to be
installed on their system . Protection against viruses was added in Windows 8 ; Windows Defender in Windows 8 resembles Microsoft Security Essentials ( MSE )
and uses the same virus definitions . In Windows 10 , Windows Defender settings are controlled by the Settings app , and the Settings button opens the Settings
app . In the Windows 10 Anniversary Update , toast notifications appear to announce the results of a scan , even if no viruses are found .
</item 12>

<item 13>
Windows Defender
Resource Manager Hyper - V Server Core Architecture Architecture of Windows NT Startup process NT Vista CSRSS Desktop Window Manager Portable Executable EXE DLL
Enhanced Write Filter Graphics Device Interface hal. dll I / O request packet Imaging Format Kernel Transaction Manager Library files Logical Disk Manager LSASS
MinWin NTLDR Ntoskrnl. exe Object Manager Open XML Paper Specification Registry Resource Protection Security Account Manager Server Message Block Shadow Copy
SMSS System Idle Process USER WHEA Win32 console Winlogon WinUSB Security Security and Maintenance BitLocker Data Execution Prevention Family Safety Kernel
Patch Protection Mandatory Integrity Control Protected Media Path User Account Control User Interface Privilege Isolation Windows Defender Windows Firewall
Compatibility COMMAND.COM Virtual DOS machine Windows on Windows WoW64 Windows Subsystem for Linux API Active Scripting WSH VBScript JScript COM ActiveX ActiveX
Document COM Structured storage DCOM OLE OLE Automation Transaction Server DirectX .
</item 13>

<item 14>
Windows Defender
Jump up ^ Hau , Kevin ( 23 June 2009 ) . `` Windows Defender and Microsoft Security Essentials '' . Microsoft Answers . Microsoft Corporation . Retrieved 8 May
2011 . Jump up ^ Marius , Marius Oiaga ( 30 August 2010 ) . `` Microsoft Security Essentials 1.0 and 2.0 Disable Windows Defender '' . Softpedia . SoftNews NET
SRL . Retrieved 8 May 2011 . Jump up ^ Windows 8 Consumer Preview : Set Up Windows 8 with the Web Installer Jump up ^ `` Protect your PC '' . Support ( 12 ed .
) . Microsoft . 8 September 2016 . Retrieved 14 December 2016 . Jump up ^ Lich , Brian ( 18 May 2017 ) . `` Windows Defender Antivirus in the Windows Defender
Security Center app '' . docs.microsoft.com . Microsoft . Jump up ^ Popa , Bogdan ( 24 August 2017 ) . `` Quick Tip : Use the Old Windows Defender in Windows 10
Creators Update '' . Softpedia . SoftNews .
</item 14>

<item 15>
The text lists Windows/DOS commands for navigation, file and disk management, processes, registry, environment, contents, scripting, networking, maintenance,
boot, development, and help. Windows Defender is Microsoft’s built-in security software: initially a free antispyware product based on GIANT AntiSpyware, it
became generally available in 2006, gained antivirus protection in Windows 8, and is enabled by default unless third-party antivirus is installed. Features
include real-time and download scanning, periodic scans
</item 15>

<item 16>
Windows Defender
Security agents Security agents monitor the computer for malicious activities . Auto Start -- Monitors lists of programs that are allowed to automatically run
when the user starts the computer System Configuration ( settings ) -- Monitors security - related settings in Windows Internet Explorer Add - ons -- Monitors
programs that automatically run when the user starts Internet Explorer Internet Explorer Configurations ( settings ) -- Monitors browser security settings
Internet Explorer Downloads -- Monitors files and programs that are designed to work with Internet Explorer Services and Drivers -- Monitors services and
drivers as they interact with Windows and programs Application Execution -- Monitors when programs start and any operations they perform while running
Application Registration -- Monitors tools and files in the operating system where programs can register to run at any time Windows Add - ons -- Monitors add -
on programs for Windows Software Explorer The Advanced Tools section allows users to discover potential vulnerabilities with a series of Software Explorers .
They provide views of startup programs , currently running software , network connected applications , and Winsock providers ( Winsock LSPs ) . In each Explorer
, every element is rated as either `` Known '' , `` Unknown '' or `` Potentially Unwanted '' .
</item 16>

<item 17>
Windows Defender
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
Windows Defender
Penton . Retrieved May 9 , 2015 . Jump up ^ `` Error message when you start a Windows Vista - based computer : ' Windows has blocked some startup programs ' ''
. Support . Microsoft . September 23 , 2011 . Archived from the original on April 7 , 2015 . Retrieved April 26 , 2017 . Jump up ^ Microsoft Standalone System
Sweeper Jump up ^ `` Windows Defender Offline '' . Microsoft.com . Microsoft . Retrieved 1 January 2012 . Jump up ^ `` Help protect my PC with Windows Defender
Offline '' Microsoft . Accessed 4 October 2016 Jump up ^ Anthony , Sebastian ( 9 May 2017 ) . `` Massive vulnerability in Windows Defender leaves most Windows
PCs vulnerable '' . Ars Technica . Condé Nast . Jump up ^ `` Microsoft Security Advisory 4022344 '' . TechNet . Microsoft . 8 May 2017 . External links ( edit )
Microsoft Security Portal ( hide ) Microsoft security products Numbers in brackets are the years of the initial release of the product . For Windows Windows
Firewall ( 2001 ) Baseline
</item 18>

<item 19>
Windows Defender
Update Windows Insider WinRE WMI Apps Alarms & Clock Calculator Calendar Camera Character Map Cortana Edge Fax and Scan Feedback Hub Get Help Groove Music
Magnifier Mail Messaging Maps Media Player Movies & TV Mobility Center Money News Narrator Notepad OneDrive OneNote Paint Paint 3D People Phone Companion Photos
Quick Assist Snipping Tool Speech Recognition Skype Sports Sticky Notes View 3D Store Tips Voice Recorder Wallet Weather Windows To Go Windows Story Remix
WordPad Xbox Shell Action Center Aero AutoPlay AutoRun ClearType Explorer Search Indexing Service IFilter Saved search Namespace Special folder Start menu
Taskbar Task View Windows Spotlight Windows XP visual styles Services Service Control Manager BITS CLFS Multimedia Class Scheduler Shadow Copy Task Scheduler
Error Reporting Wireless Zero Configuration File systems CDFS DFS exFAT IFS FAT NTFS Hard link Junction point Mount Point Reparse point Symbolic link TxF EFS
ReFS UDF Server Domains Active Directory DNS Group Policy Roaming user profiles Folder redirection Distributed Transaction Coordinator MSMQ Windows Media
Services Rights Management Services IIS Remote Desktop Services WSUS SharePoint Network Access Protection PWS DFS Replication Remote Differential Compression
Print Services for UNIX Remote Installation Services Windows Deployment Services System Resource Manager Hyper - V Server Core Architecture Architecture of
Windows NT Startup process NT Vista CSRSS Desktop Window
</item 19>

<item 20>
Windows Defender
Retrieved 13 June 2017 . Jump up ^ `` How to Remove an Active - X Control in Windows '' . Microsoft . Retrieved 31 December 2017 . Jump up ^
http://www.windowscentral.com/whats-new-windows-defender-windows-10-anniversary-update ^ Jump up to : Thurrot , Paul ( 6 October 2010 ) . `` Microsoft Windows
Anti-Spyware Preview : Paul Thurott 's SuperSite for Windows '' . SuperSite for Windows . Retrieved 26 November 2013 . Jump up ^ `` Microsoft Acquires
Anti-Spyware Leader GIANT Company '' . PressPass . Microsoft . December 16 , 2004 . Retrieved 11 November 2009 . Jump up ^ `` Gates Highlights Progress on
Security , Outlines Next Steps for Continued Innovation '' . PressPass . Microsoft Corporation . February 15 , 2005 . Retrieved 11 November 2009 . Jump up ^
Thurrott , Paul ( 14 February 2006 ) . `` Windows Defender Beta 2 Review : Paul Thurrott 's SuperSite for Windows '' .
</item 20>
=== END ITEM id=7e422170c0bf34b9 ===
