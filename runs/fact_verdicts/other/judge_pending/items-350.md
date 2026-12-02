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

=== ITEM id=cbb1953471cdc77d ===
Gold sentences and facts:
Sentence 0: Within the oral mucosa ( a mucous membrane ) lining the mouth and also on the tongue and palates and mouth floor , are the minor salivary glands ; their secretions are mainly mucous and are innervated by the facial nerve ( the seventh cranial nerve ) . The glands also secrete amylase a first stage in the breakdown of food acting on the carbohydrate in the food to transform the starch content into maltose . There are other glands on the surface of the tongue that encircle taste buds on the back part of the tongue and these also produce lingual lipase . Lipase is a digestive enzyme that catalyses the hydrolysis of lipids ( fats ) . These glands are termed Von Ebner 's glands which have also been shown to have another function in the secretion of histatins which offer an early defense ( outside of the immune system ) against microbes in food , when it makes contact with these glands on the tongue tissue . Sensory information can stimulate the secretion of saliva providing the necessary fluid for the tongue to work with and also to ease swallowing of the food .
  Fact 0.0: The minor salivary glands are within the oral mucosa, which is a mucous membrane lining the mouth.
  Fact 0.1: The minor salivary glands are also located on the tongue, the palates, and the mouth floor.
  Fact 0.2: The secretions of the minor salivary glands are mainly mucous.
  Fact 0.3: The minor salivary glands are innervated by the facial nerve.
  Fact 0.4: The facial nerve is the seventh cranial nerve.
  Fact 0.5: The minor salivary glands also secrete amylase.
  Fact 0.6: Amylase is a first stage in the breakdown of food.
  Fact 0.7: Amylase acts on the carbohydrate in food to transform the starch content into maltose.
  Fact 0.8: Other glands on the surface of the tongue encircle taste buds on the back part of the tongue.
  Fact 0.9: These tongue glands also produce lingual lipase.
  Fact 0.10: Lipase is a digestive enzyme.
  Fact 0.11: Lipase catalyses the hydrolysis of lipids (fats).
  Fact 0.12: The tongue glands that produce lingual lipase are termed Von Ebner's glands.
  Fact 0.13: Von Ebner's glands have also been shown to have another function in the secretion of histatins.
  Fact 0.14: Histatins offer an early defense against microbes in food, outside of the immune system.
  Fact 0.15: Histatins act against microbes in food when the food makes contact with the glands on the tongue tissue.
  Fact 0.16: Sensory information can stimulate the secretion of saliva.
  Fact 0.17: Saliva provides the necessary fluid for the tongue to work with.
  Fact 0.18: Saliva also eases swallowing of the food.

Retrieved items:
<item 1>
Human digestive system
Their secretions are vital to the functioning of the organ . There are many specialised cells of the GI tract . These include the various cells of the gastric
glands , taste cells , pancreatic duct cells , enterocytes and microfold cells . Some parts of the digestive system are also part of the excretory system ,
including the large intestine . Mouth ( edit ) The mouth is the first part of the gastrointestinal tract and is equipped with several structures that begin the
first processes of digestion . These include salivary glands , teeth and the tongue . The mouth consists of two regions ; the vestibule and the oral cavity
proper . The vestibule is the area between the teeth , lips and cheeks , and the rest is the oral cavity proper . Most of the oral cavity is lined with oral
mucosa , a mucous membrane that produces a lubricating mucus , of which only a small amount is needed . Mucous membranes vary in structure in the different
regions of the body but they all produce a lubricating mucus , which is either secreted by surface cells or more usually by underlying glands . The mucous
membrane in the mouth continues as the thin mucosa which lines the bases of the teeth .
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
Small intestine
`` Small bowel review : Normal physiology , part 2 '' . Dig Dis Sci. 48 ( 8 ) : 1565 -- 81 . doi : 10.1023 / A : 1024724109128 . PMID 12924652 . External links
( edit ) Small intestine at the Human Protein Atlas ( hide ) Anatomy of the gastrointestinal tract , excluding the mouth Upper Pharynx Muscles Spaces
peripharyngeal retropharyngeal parapharyngeal retrovisceral danger prevertebral Pterygomandibular raphe Pharyngeal raphe Buccopharyngeal fascia Pharyngobasilar
fascia Piriform sinus Esophagus Sphincters upper lower glands Stomach Curvatures greater lesser Angular incisure Cardia Body Fundus Pylorus antrum canal
sphincter Gastric mucosa Gastric folds Microanatomy Gastric pits Gastric glands Cardiac glands Fundic glands Pyloric glands Foveolar cell Parietal cell Gastric
chief cell Enterochromaffin - like cell Lower Small intestine Microanatomy Intestinal villus Intestinal gland Enterocyte Enteroendocrine cell
</item 3>

<item 4>
Human digestive system
This produces a bolus which can be swallowed down the esophagus and into the stomach . Here it is mixed with gastric juice until it passes into the duodenum
where it is mixed with a number of enzymes produced by the pancreas . Saliva also contains a catalytic enzyme called amylase which starts to act on food in the
mouth . Another digestive enzyme called lingual lipase is secreted by some of the lingual papillae on the tongue and also from serous glands in the main
salivary glands . Digestion is helped by the mastication of food by the teeth and also by the muscular actions of peristalsis and segmentation contractions .
Gastric juice in the stomach is essential for the continuation of digestion as is the production of mucus in the stomach . Peristalsis is the rhythmic
contraction of muscles that begins in the esophagus and continues along the wall of the stomach and the rest of the gastrointestinal tract . This initially
results in the production of chyme which when fully broken down in the small intestine is absorbed as chyle into the lymphatic system . Most of the digestion of
food takes place in the small intestine .
</item 4>

<item 5>
Small intestine
The three major classes of nutrients that undergo digestion are proteins , lipids ( fats ) and carbohydrates : Proteins are degraded into small peptides and
amino acids before absorption . Chemical breakdown begins in the stomach and continues in the small intestine . Proteolytic enzymes , including trypsin and
chymotrypsin , are secreted by the pancreas and cleave proteins into smaller peptides . Carboxypeptidase , which is a pancreatic brush border enzyme , splits
one amino acid at a time . Aminopeptidase and dipeptidase free the end amino acid products . Lipids ( fats ) are degraded into fatty acids and glycerol .
Pancreatic lipase breaks down triglycerides into free fatty acids and monoglycerides . Pancreatic lipase works with the help of the salts from the bile secreted
by the liver and stored in the gall bladder . Bile salts attach to triglycerides to help emulsify them , which aids access by pancreatic lipase .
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
Cystic duct Common bile duct Ampulla of Vater Sphincter of Oddi Cells Cholecystocyte Pancreas Gross Tail Body Neck Head ( Uncinate process ) Ducts main
accessory Microanatomy Pancreatic islets Centroacinar cell Stellate cell Physiology of the gastrointestinal system GI tract Upper Exocrine Chief cells
Pepsinogen Parietal cells Gastric acid Intrinsic factor Foveolar cells HCO Mucus Goblet cells Mucus Processes Swallowing Vomiting Fluids Saliva Gastric acid
Lower Enteric nervous system Submucous plexus Myenteric plexus Endocrine / paracrine G cells gastrin D cells somatostatin ECL cells Histamine enterogastrone : I
cells CCK K cells GIP S cells secretin Enteroendocrine cells Enterochromaffin cell APUD cell Fluids Intestinal juice Processes Segmentation contractions
Migrating motor complex Borborygmus Defecation Either / both Processes Peristalsis ( Interstitial cell of Cajal Basal electrical rhythm ) Gastrocolic reflex
Digestion Enterocyte Accessory Fluids Bile Pancreatic juice Processes
</item 7>

<item 8>
Small intestine
This occurs because the lipase is water - soluble but the fatty triglycerides are hydrophobic and tend to orient towards each other and away from the watery
intestinal surroundings . The bile salts emulsify the triglycerides in the watery surroundings until the lipase can break them into the smaller components that
are able to enter the villi for absorption . Some carbohydrates are degraded into simple sugars , or monosaccharides ( e.g. , glucose ) . Pancreatic amylase
breaks down some carbohydrates ( notably starch ) into oligosaccharides . Other carbohydrates pass undigested into the large intestine and further handling by
intestinal bacteria . Brush border enzymes take over from there . The most important brush border enzymes are dextrinase and glucoamylase , which further break
down oligosaccharides . Other brush border enzymes are maltase , sucrase and lactase . Lactase is absent in some adult humans and , for them , lactose , like
most poly - saccharides , is not digested in the small intestine . Some carbohydrates , such as cellulose , are not digested at all , despite being made of
multiple glucose units .
</item 8>

<item 9>
Human digestive system
The large intestine includes the rectum and anal canal . Small intestine ( edit ) Lower GI tract - 3 ) Small intestine ; 5 ) Cecum ; 6 ) Large intestine
Duodenum Food starts to arrive in the small intestine one hour after it is eaten , and after two hours the stomach has emptied . Until this time the food is
termed a bolus . It then becomes the partially digested semi-liquid termed chyme . In the small intestine , the pH becomes crucial ; it needs to be finely
balanced in order to activate digestive enzymes . The chyme is very acidic , with a low pH , having been released from the stomach and needs to be made much
more alkaline . This is achieved in the duodenum by the addition of bile from the gall bladder combined with the bicarbonate secretions from the pancreatic duct
and also from secretions of bicarbonate - rich mucus from duodenal glands known as Brunner 's glands . The chyme arrives in the intestines having been released
from the stomach through the opening of the pyloric sphincter . The resulting alkaline fluid mix neutralises the gastric acid which would damage the lining of
the intestine .
</item 9>

<item 10>
Human digestive system
In the duodenum , pancreatic lipase is secreted together with a co-enzyme , colipase to further digest the fat content of the chyme . From this breakdown ,
smaller particles of emulsified fats called chylomicrons are produced . There are also digestive cells called enterocytes lining the intestines ( the majority
being in the small intestine ) . They are unusual cells in that they have villi on their surface which in turn have innumerable microvilli on their surface .
All these villi make for a greater surface area , not only for the absorption of chyme but also for its further digestion by large numbers of digestive enzymes
present on the microvilli . The chylomicrons are small enough to pass through the enterocyte villi and into their lymph capillaries called lacteals . A milky
fluid called chyle , consisting mainly of the emulsified fats of the chylomicrons , results from the absorbed mix with the lymph in the lacteals . Chyle is then
transported through the lymphatic system to the rest of the body .
</item 10>

<item 11>
Human digestive system
Chyle is then transported through the lymphatic system to the rest of the body . The suspensory muscle marks the end of the duodenum and the division between
the upper gastrointestinal tract and the lower GI tract . The digestive tract continues as the jejunum which continues as the ileum . The jejunum , the
midsection of the small intestine contains circular folds , flaps of doubled mucosal membrane which partially encircle and sometimes completely encircle the
lumen of the intestine . These folds together with villi serve to increase the surface area of the jejunum enabling an increased absorption of digested sugars ,
amino acids and fatty acids into the bloodstream . The circular folds also slow the passage of food giving more time for nutrients to be absorbed . The last
part of the small intestine is the ileum . This also contains villi and vitamin B12 ; bile acids and any residue nutrients are absorbed here . When the chyme is
exhausted of its nutrients the remaining waste material changes into the semi-solids called feces , which pass to the large intestine , where bacteria in the
gut flora further break down residual proteins and starches .
</item 11>

<item 12>
Human digestive system
Elastase is also produced . Smaller amounts of lipase and amylase are secreted . The pancreas also secretes phospholipase A2 , lysophospholipase , and
cholesterol esterase . The precursor zymogens , are inactive variants of the enzymes ; which avoids the onset of pancreatitis caused by autodegradation . Once
released in the intestine , the enzyme enteropeptidase present in the intestinal mucosa activates trypsinogen by cleaving it to form trypsin ; further cleavage
results in chymotripsin . Lower gastrointestinal tract ( edit ) Main article : Gastrointestinal tract The lower gastrointestinal tract ( GI ) , includes the
small intestine and all of the large intestine . The intestine is also called the bowel or the gut . The lower GI starts at the pyloric sphincter of the stomach
and finishes at the anus . The small intestine is subdivided into the duodenum , the jejunum and the ileum . The cecum marks the division between the small and
large intestine . The large intestine includes the rectum and anal canal .
</item 12>

<item 13>
Human digestive system
The pancreas produces and releases important digestive enzymes in the pancreatic juice that it delivers to the duodenum . The pancreas lies below and at the
back of the stomach . It connects to the duodenum via the pancreatic duct which it joins near to the bile duct 's connection where both the bile and pancreatic
juice can act on the chyme that is released from the stomach into the duodenum . Aqueous pancreatic secretions from pancreatic duct cells contain bicarbonate
ions which are alkaline and help with the bile to neutralise the acidic chyme that is churned out by the stomach . The pancreas is also the main source of
enzymes for the digestion of fats and proteins . Some of these are released in response to the production of CKK in the duodenum . ( The enzymes that digest
polysaccharides , by contrast , are primarily produced by the walls of the intestines . ) The cells are filled with secretory granules containing the precursor
digestive enzymes . The major proteases , the pancreatic enzymes which work on proteins , are trypsinogen and chymotrypsinogen . Elastase is also produced .
</item 13>

<item 14>
Human digestive system
It is from these ganglia that many of the gastric plexuses arise . Development ( edit ) Main article : Development of the digestive system Early in embryonic
development , the embryo has three germ layers and abuts a yolk sac . During the second week of development , the embryo grows and begins to surround and
envelop portions of this sac . The enveloped portions form the basis for the adult gastrointestinal tract . Sections of this foregut begin to differentiate into
the organs of the gastrointestinal tract , such as the oesophagus , stomach , and intestines . During the fourth week of development , the stomach rotates . The
stomach , originally lying in the midline of the embryo , rotates so that its body is on the left . This rotation also affects the part of the gastrointestinal
tube immediately below the stomach , which will go on to become the duodenum . By the end of the fourth week , the developing duodenum begins to spout a small
outpouching on its right side , the hepatic diverticulum , which will go on to become the biliary tree .
</item 14>

<item 15>
Human digestive system
This breaks down fats to some degree though is not as efficient as the pancreatic lipase . The pylorus , the lowest section of the stomach which attaches to the
duodenum via the pyloric canal , contains countless glands which secrete digestive enzymes including gastrin . After an hour or two , a thick semi-liquid called
chyme is produced . When the pyloric sphincter , or valve opens , chyme enters the duodenum where it mixes further with digestive enzymes from the pancreas ,
and then passes through the small intestine , where digestion continues . When the chyme is fully digested , it is absorbed into the blood . 95 % of absorption
of nutrients occurs in the small intestine . Water and minerals are reabsorbed back into the blood in the colon of the large intestine , where the environment
is slightly acidic . Some vitamins , such as biotin and vitamin K produced by bacteria in the gut flora of the colon are also absorbed . The parietal cells in
the fundus of the stomach , produce a glycoprotein called intrinsic factor which is essential for the absorption of vitamin B12 .
</item 15>

<item 16>
Small intestine
Small intestine - wikipedia Small intestine Jump to : navigation , search Small Intestine Diagram showing the small intestine and surrounding structures Details
System Digestive system Artery Superior mesenteric artery Vein Hepatic portal vein Nerve Celiac ganglia , vagus Lymph Intestinal lymph trunk Identifiers Latin
Intestinum tenue MeSH D007421 TA A05. 6.01. 001 FMA 7200 Anatomical terminology ( edit on Wikidata ) The small intestine or small bowel is the part of the
gastrointestinal tract between the stomach and the large intestine , and is where most of the end absorption of food takes place . The small intestine has three
distinct regions -- the duodenum , jejunum , and ileum . The duodenum is the shortest part of the small intestine and is where preparation for absorption begins
. It also receives bile and pancreatic juice through the pancreatic duct , controlled by the sphincter of Oddi . The primary function of the small intestine is
the absorption of nutrients and minerals from food , using small finger - like protrusions called villi .
</item 16>

<item 17>
Human digestive system
Cecum ( edit ) Cecum and beginning of ascending colon The cecum is a pouch marking the division between the small intestine and the large intestine . The cecum
receives chyme from the last part of the small intestine , the ileum , and connects to the ascending colon of the large intestine . At this junction there is a
sphincter or valve , the ileocecal valve which slows the passage of chyme from the ileum , allowing further digestion . It is also the site of the appendix
attachment . Large intestine ( edit ) In the large intestine , the passage of the digesting food in the colon is a lot slower , taking from 12 to 50 hours until
it is removed by defecation . The colon mainly serves as a site for the fermentation of digestible matter by the gut flora . The time taken varies considerably
between individuals . The remaining semi-solid waste is termed feces and is removed by the coordinated contractions of the intestinal walls , termed peristalsis
, which propels the excreta forward to reach the rectum and exit via defecation from the anus .
</item 17>

<item 18>
Human digestive system
Sensory information can stimulate the secretion of saliva providing the necessary fluid for the tongue to work with and also to ease swallowing of the food .
Saliva ( edit ) Main article : Saliva Saliva moistens and softens food , and along with the chewing action of the teeth , transforms the food into a smooth
bolus . The bolus is further helped by the lubrication provided by the saliva in its passage from the mouth into the esophagus . Also of importance is the
presence in saliva of the digestive enzymes amylase and lipase . Amylase starts to work on the starch in carbohydrates , breaking it down into the simple sugars
of maltose and dextrose that can be further broken down in the small intestine . Saliva in the mouth can account for 30 % of this initial starch digestion .
Lipase starts to work on breaking down fats . Lipase is further produced in the pancreas where it is released to continue this digestion of fats . The presence
of salivary lipase is of prime importance in young babies whose pancreatic lipase has yet to be developed .
</item 18>

<item 19>
Small intestine
The parts of the intestine are as follows : Layer Duodenum Jejunum Ileum Serosa 1st part serosa , 2nd -- 4th adventitia Normal Normal Muscularis externa
Longitudinal and circular layers , with Auerbach 's ( myenteric ) plexus in between Same as duodenum Same as duodenum Submucosa Brunner 's glands and Meissner
's ( submucosal ) plexus No BG No BG Mucosa : muscularis mucosae Normal Normal Normal Mucosa : lamina propria No PP No PP Peyer 's patches Mucosa : intestinal
epithelium Simple columnar . Contains goblet cells , Paneth cells Similar to duodenum ? Development ( edit ) See also : Development of the digestive system The
small intestine develops from the midgut of the primitive gut tube . By the fifth week of embryological life , the ileum begins to grow longer at a very fast
rate , forming a U-shaped fold called the primary intestinal loop . The loop grows so fast in length that it outgrows the abdomen and protrudes through the
umbilicus .
</item 19>

<item 20>
Small intestine
By week 10 , the loop retracts back into the abdomen . Between weeks six and ten the small intestine rotates anticlockwise , as viewed from the front of the
embryo . It rotates a further 180 degrees after it has moved back into the abdomen . This process creates the twisted shape of the large intestine . Function (
edit ) Food from the stomach is allowed into the duodenum through the pylorus by a muscle called the pyloric sphincter . Digestion ( edit ) The small intestine
is where most chemical digestion takes place . Many of the digestive enzymes that act in the small intestine are secreted by the pancreas and liver and enter
the small intestine via the pancreatic duct . Pancreatic enzymes and bile from the gallbladder enter the small intestine in response to the hormone
cholecystokinin , which is produced in the small intestine in response to the presence of nutrients . Secretin , another hormone produced in the small intestine
, causes additional effects on the pancreas , where it promotes the release of bicarbonate into the duodenum in order to neutralize the potentially harmful acid
coming from the stomach .
</item 20>
=== END ITEM id=cbb1953471cdc77d ===

=== ITEM id=fbaca0e73de47c7b ===
Gold sentences and facts:
Sentence 0:  He finished second to Paul Hornung in voting for the Heisman Trophy in 1956.
  Fact 0.0: The person finished second in voting for the Heisman Trophy in 1956.
  Fact 0.1: Paul Hornung finished first in that Heisman Trophy voting in 1956.
Sentence 1: Paul Vernon Hornung (born December 23, 1935), nicknamed "The Golden Boy", is a former professional American football player, a Hall of Fame running back for the Green Bay Packers of the National Football League (NFL) from 1957 to 1966, winning four NFL titles and the first Super Bowl.
  Fact 1.0: Paul Vernon Hornung was born on December 23, 1935.
  Fact 1.1: Paul Vernon Hornung is nicknamed "The Golden Boy".
  Fact 1.2: Paul Vernon Hornung is a former professional American football player.
  Fact 1.3: Paul Vernon Hornung is a Hall of Fame running back.
  Fact 1.4: Paul Vernon Hornung played for the Green Bay Packers of the National Football League (NFL).
  Fact 1.5: Paul Vernon Hornung played for the Green Bay Packers from 1957 to 1966.
  Fact 1.6: Paul Vernon Hornung won four NFL titles.
  Fact 1.7: Paul Vernon Hornung won the first Super Bowl.

Retrieved items:
<item 1>
Paul Hornung
Paul Vernon Hornung (born December 23, 1935), nicknamed "The Golden Boy", is a former professional American football player, a Hall of Fame running back for the
Green Bay Packers of the National Football League (NFL) from 1957 to 1966, winning four NFL titles and the first Super Bowl.

 He is the first in pro football history to win the Heisman Trophy, be selected as the first overall selection in the NFL Draft, win the NFL most valuable
player award, and be inducted into both the professional and college football halls of fame.
</item 1>

<item 2>
Heisman curse
The Heisman curse is a term coined to reference a two-part assertion of a negative future for the winning player of the Heisman Trophy.

 The "curse" supposes that any college football player who wins the Heisman plays on a team that will likely lose its subsequent bowl game.

 The trend of post-award failure has garnered the attention of the mainstream media.

 Talk of a curse in relation to bowl results was particularly prevalent from 2003 to 2008, when six Heisman Trophy winners compiled a cumulative 1–5 bowl game
record, and five of those six led number one ranked teams into the Bowl Championship Series (BCS) National Championship Game as favorites (Heisman Trophy
winners, including Reggie Bush, who gave back his Heisman Trophy, are 4–8 overall in the BCS National Championship Game and College Football Playoff National
Championship, although prior to 2009 they were 1–6).

 Additionally, the Heisman curse asserts that in most cases a Heisman winner will have either a poor career in the National Football League (NFL), or in fact
not even see such a football career at all.
</item 2>

<item 3>
The entries span college and professional football, plus other athletics. Georgia Southern won six FCS titles, 10 SoCon championships, and the Sun Belt outright
in its 2014 FBS debut. Featured season records include Alabama (1997: 4–7; 1983: 8–4; 1906: 5–1; 1905: 6–4), Auburn’s inaugural team (1892: 2–2), and
Connecticut Aggies (189
</item 3>

<item 4>
Terry Baker
Terry Wayne Baker (born May 5, 1941) is a former American football and basketball player.

 He played college football and college basketball at the Oregon State University.

 He played as a quarterback for the Oregon State Beavers football team from 1960 to 1962, winning the Heisman Trophy as senior.

 In the spring of his senior year, he played in the Final Four of the 1963 NCAA Men's Division I Basketball Tournament with the Oregon State Beavers men's
basketball team.

 To date, he is the only athlete to win a Heisman Trophy and play in the Final Four.

 Baker was the first overall pick in the 1963 NFL draft and played with the Los Angeles Rams of the National Football League (NFL) from 1963 to 1965.

 He then played for one season in the Canadian Football League (CFL) with the Edmonton Eskimos, in 1966.

 Baker was inducted into the College Football Hall of Fame in 1982.
</item 4>

<item 5>
The entries profile NFL/CFL players, coaches, executives, and records. Jim O’Brien won Super Bowl V for Baltimore with a last-second field goal; Marc Mueller
coaches Calgary, and Johnny Bright and George Reed are CFL legends. Damon Allen retired with 72,381 passing yards. The NFL’s seven-member 2,000-yard club began
with O.J. Simpson; Eric Dickerson holds the record (2,105). Philadelphia’s 2010 “Miracle at the New Meadowlands”
</item 5>

<item 6>
Heisman Trophy
The Heisman Memorial Trophy (usually known colloquially as the Heisman Trophy or The Heisman), is awarded annually to the most outstanding player in college
football in the United States whose performance best exhibits the pursuit of excellence with integrity.

 Winners epitomize great ability combined with diligence, perseverance, and hard work.

 It is presented by the Heisman Trophy Trust in early December before the postseason bowl games.
</item 6>

<item 7>
1906 Alabama Crimson White football team
The 1906 Alabama Crimson White football team (variously "Alabama", "UA" or "Bama") represented the University of Alabama in the 1906 Southern Intercollegiate
Athletic Association football season.

 It was Alabama's 14th overall and 11th season as a member of the Southern Intercollegiate Athletic Association (SIAA).

 The team was led by head coach J. W. H. Pollard, in his first year, and played their home games at both the University of Alabama Quad in Tuscaloosa and the
Birmingham Fairgrounds in Birmingham, Alabama.

 They finished the season with a record of five wins and one loss (5–1 overall, 3–1 in the SIAA).
</item 7>

<item 8>
Dolph Pulliam
Adolphus "Dolph" Pulliam (born March 14, 1946 in West Point, Mississippi) is a former American basketball player.

 He played collegiately at Drake University.

 He was named to Drake University's All-Century basketball team.

 He helped lead the Drake men's basketball team to the 1969 Final Four and a third-place finish.

 On 7 February 2009, Drake University retired Pulliam's #5 jersey that he wore for the Bulldogs.
</item 8>

<item 9>
2012 Texas A&amp;M vs. Alabama football game
The 2012 Texas A&M vs. Alabama football game was a college football game between the Texas A&M Aggies and Alabama Crimson Tide at Bryant–Denny Stadium in
Tuscaloosa, Alabama.

 This was the game where Texas A&M freshman quarterback and eventual Heisman Trophy winner Johnny Manziel completed 24 of 31 passes, had 253 passing yards, and
two passing touchdowns with 92 rushing yards to help No. 15 Texas A&M upset No. 1 Alabama 29–24, which led him to being the first freshman to win the Heisman
Trophy.
</item 9>

<item 10>
Heisman curse
Although many Heisman winners have not enjoyed success at the professional level, including players like Matt Leinart, Andre Ware, Jason White, Rashaan Salaam,
Eric Crouch, Ty Detmer, Troy Smith and Gino Torretta, proponents of the "curse" rarely cite highly successful players such as Barry Sanders, Charles Woodson,
Eddie George, Tim Brown, Bo Jackson, Marcus Allen, Earl Campbell, and Tony Dorsett among the notables.
</item 10>

<item 11>
1997 Tennessee Volunteers football team
However, the Vols' defense could not stop Nebraska's rushing attack, giving up more than 400 yards on the ground in a 42–17 loss.

 As a senior, Manning won numerous awards.

 He was a consensus first-team All-American and won the Maxwell Award, the Davey O'Brien Award, the Johnny Unitas Award, and the Best College Football Player
ESPY Award, among others.

 However, he did not win the Heisman Trophy, finishing runner-up to Charles Woodson, a CB from Michigan, and the only defensive player ever to win the Heisman
Trophy.
</item 11>

<item 12>
Frank Eliscu
Frank Eliscu (1912–1996) was an American sculptor and art teacher who designed and created the Heisman Memorial Football Trophy in 1935 when he was only 20
years old.

 The first Heisman Trophy, a strong young bull of a football player cast in bronze, was presented to a college football player in 1935, and is considered one of
the greatest honors a college athlete can receive.

 Over the years the Heisman Committee has paid tribute to Eliscu and his creation several times, and in 1985, the Heisman Committee invited him to speak at the
50th Anniversary Heisman ceremonies.
</item 12>

<item 13>
Damon Allen
Damon Allen (born July 29, 1963) is a former professional quarterback who played in the Canadian Football League.

 He is currently second in all-time professional football passing yards and second in all-time CFL passing yards after he was surpassed for first place by the
Montréal Alouettes' Anthony Calvillo on October 10, 2011.

 He is pro-football's combined passing & rushing leader with a total of 84,301 yards.

 Allen retired as professional football's all-time leading passer with 72,381 passing yards after he surpassed Warren Moon's total of 70,553 yards (in both the
CFL and NFL combined) on September 4, 2006 in the annual Labour Day Classic.

 He also retired in third place in all-time CFL rushing yards with 11,920 yards, behind Mike Pringle and George Reed.

 The 2007 season marked Allen's twenty-third season in the CFL and he officially announced his retirement on May 28, 2008 at age 44.

 Allen is the younger brother of Pro Football Hall of Famer Marcus Allen.
</item 13>

<item 14>
Don Looney
John Don Looney (September 2, 1916 – April 5, 2015) was a professional American football end in the National Football League.

 He was born in Sulphur Springs, Texas.

 He played three seasons for the Philadelphia Eagles (1940) and the Pittsburgh Steelers (1941–1942).

 He was the first receiver in NFL history to have over 100 yards receiving in each of his first two games, a feat which was not equaled until the 2008 NFL
season by another Eagles wide receiver, DeSean Jackson.

 At the time of his death, Looney was the second oldest living former NFL player.

 He was the father of NFL running back Joe Don Looney, who later died in a one-person motorcycle accident after his NFL career ended.
</item 14>

<item 15>
Johnny Bright
Johnny D. Bright (June 11, 1930 – December 14, 1983) was a professional Canadian football player in the Canadian Football League.

 He played college football at Drake University.

 He is a member of the Canadian Football Hall of Fame, the National Football Foundation's College Football Hall of Fame, the Missouri Valley Conference Hall of
Fame, the Edmonton Eskimos Wall of Honour, the Alberta Sports Hall of Fame, and the "Des Moines Register's" Iowa Sports Hall of Fame.
</item 15>

<item 16>
1976 NCAA Division I football season
The 1976 NCAA Division I football season ended with a championship for the Panthers of the University of Pittsburgh.

 Led by head coach Johnny Majors (voted the AFCA Coach of the Year), the Pitt Panthers brought a college football championship to the home of the defending pro
football champions, the Steelers.

 Pitt also had the Heisman Trophy winner, Tony Dorsett; the Panthers had been ranked ninth in the preseason AP poll.
</item 16>

<item 17>
Johnny Majors
John Terrill Majors (born May 21, 1935) is a former American football player and coach.

 A standout halfback at the University of Tennessee, he was an All-American in 1956 and a two-time winner of the Southeastern Conference Most Valuable Player
award, in 1955 and 1956.

 He finished second to Paul Hornung in voting for the Heisman Trophy in 1956.

 Majors served as the head football coach at Iowa State University (1968–1972), the University of Pittsburgh (1973–1976, 1993–1996), and Tennessee (1977–1992),
compiling a career college football record of 185–137–10.

 His 1976 Pittsburgh squad won a national championship after capping a 12–0 season with a victory in the Sugar Bowl.

 Majors was inducted into the College Football Hall of Fame as a player in 1987.
</item 17>

<item 18>
Jack Kaiser
John Warren Kaiser (born October 6, 1926) is Athletics Director Emeritus at St. John's University in Queens, NY.

 He was an American baseball player, college coach, and administrator.

 As a player, he helped St. John's to the 1949 College World Series.

 After a brief minor league career, he became head coach at St. John's and led the now-named St. John's Red Storm baseball team to eleven postseason
appearances, including three trips to the College World Series in his 18-year career as head coach.

 He then became athletic director at St. John's, and was instrumental in the establishment of the Big East Conference.

 He was inducted into the ABCA Hall of Fame in 1979, and the Big East Conference Baseball Tournament Most Outstanding Player Award is named in his honor.

 Jack Kaiser Stadium, home baseball field of the Red Storm, is also named in his honor.
</item 18>

<item 19>
1997 Tennessee Volunteers football team
The 1997 Tennessee Volunteers football team represented the University of Tennessee during the 1997 NCAA Division I-A football season.

 Quarterback Peyton Manning had already completed his degree in three years, and had been projected to be the top overall pick in the 1997 NFL Draft, but
returned to Tennessee for his senior year.

 The Volunteers opened the season with victories against Texas Tech and UCLA, but for the third time in his career, Manning fell to Florida, 33–20.

 The Vols won the rest of their regular season games, finishing 10–1, and advanced to the SEC Championship Game against Auburn.

 Down 20–7, Manning led the Vols to a 30–29 victory.

 Throwing for four touchdowns, he was named the game's MVP, but injured himself in the process.

 The #3 Vols were matched up with #2 Nebraska in the Orange Bowl.

 Had Tennessee won and top-ranked Michigan lost to Washington State in the Rose Bowl, the Vols would have been expected to win the national championship.
</item 19>

<item 20>
Charlie Ward
Charlie Ward Jr. (born October 12, 1970) is a retired American professional NBA basketball player, college football Heisman Trophy winner, Davey O'Brien Award
winner and a Major League Baseball draftee.

 Despite his NCAA football success, Ward was one of the very few players who won a Heisman trophy but was not drafted in the NFL draft.

 He won the College Football National Championship with the Florida State University Seminoles.

 Ward played several years with the New York Knicks and started in the NBA Finals.

 He was inducted in the College Football Hall of Fame in 2006.

 An avid tennis player, Ward also displayed his skills at the Arthur Ashe Tennis Tournament in 1994.
</item 20>
=== END ITEM id=fbaca0e73de47c7b ===

=== ITEM id=b91c2cb0a7d118ae ===
Gold sentences and facts:
Sentence 0: The skogsrå , (Forest Rå), "Skogsfrun" (The Mistress of the Forest), "Skogssnuvan", "Skogsnymfen" (Forest Nymph), "Råndan" (the Rå) or "huldra", was a mythical creature of the forest, or Rå, in Swedish folklore.
  Fact 0.0: The skogsrå is also called Forest Rå.
  Fact 0.1: The skogsrå is also called Skogsfrun (The Mistress of the Forest).
  Fact 0.2: The skogsrå is also called Skogssnuvan.
  Fact 0.3: The skogsrå is also called Skogsnymfen (Forest Nymph).
  Fact 0.4: The skogsrå is also called Råndan (the Rå).
  Fact 0.5: The skogsrå is also called huldra.
  Fact 0.6: The skogsrå was a mythical creature of the forest, also called Rå, in Swedish folklore.
Sentence 1: A hulder is a seductive forest creature found in Scandinavian folklore.
  Fact 1.0: A hulder is a seductive forest creature.
  Fact 1.1: Hulder creatures are found in Scandinavian folklore.

Retrieved items:
<item 1>
Skogsrå
The skogsrå , (Forest Rå), "Skogsfrun" (The Mistress of the Forest), "Skogssnuvan", "Skogsnymfen" (Forest Nymph), "Råndan" (the Rå) or "huldra", was a mythical
creature of the forest, or Rå, in Swedish folklore.
</item 1>

<item 2>
Richard Lund
Richard Lund (9 July 1885 – 27 September 1960) was a Swedish film and theatre actor.

 He made his stage debut at Stora Teatern in Gothenburg in 1904 and later appeared in 73 films between 1912 and 1952, making his most important roles during the
silent film era.

 Among his best-known roles is that of Sir Archie in Mauritz Stiller's "Sir Arne's Treasure" (1919).

 He was the most prominent "first lover" of Swedish film during his heyday.
</item 2>

<item 3>
Erotikon (1920 film)
Erotikon is a 1920 Swedish romantic comedy film directed by Mauritz Stiller, starring Tora Teje, Karin Molander, Anders de Wahl and Lars Hanson.

 It is based on the 1917 play "A kék róka" by Ferenc Herczeg.

 The story revolves around an entomology professor obsessed with the sexual life of bugs, and his easygoing wife who is courted by two suitors.
</item 3>

<item 4>
Jenny Nyström
Jenny Eugenia Nyström (13 or 15 June 1854 in Kalmar, Sweden – 17 January 1946 in Stockholm) was a painter and illustrator who is mainly known as the person who
created the Swedish image of the "jultomte" on numerous Christmas cards and magazine covers, thus linking the Swedish version of Santa Claus to the gnomes of
Scandinavian folklore.
</item 4>

<item 5>
Gertrud Dahlgren
Gertrud Dahlgren (1931–2009) was a Swedish botanist.

 She was born at Klippan in Scania, and after graduating from university at Helsingborg went to the University of Lund for graduate studies.

 There she obtained her M.Sc.

 in chemistry and biology.

 She was married to fellow botanist Rolf Dahlgren (1932–1987), who was killed in a car accident.

 The couple had three children, Susanna, Helena and Fredrik.

 She died in December 2009 at the age of 78.
</item 5>

<item 6>
Hulder
A hulder is a seductive forest creature found in Scandinavian folklore.

 (Her name derives from a root meaning "covered" or "secret".)

 In Norwegian folklore, she is known as huldra ("the [archetypal] hulder", though folklore presupposes that there is an entire Hulder race and not just a single
individual).

 She is known as the skogsrå "forest spirit" or Tallemaja "pine tree Mary" in Swedish folklore, and ulda in Sámi folklore.

 Her name suggests that she is originally the same being as the völva divine figure Huld and the German Holda.
</item 6>

<item 7>
Kukeri
Kukeri (Bulgarian: кукери ; singular: kuker, кукер) are elaborately costumed Bulgarian men who perform traditional rituals intended to scare away evil spirits.

 Closely related traditions are found throughout the Balkans and Greece (including Romania and the Pontus).

 The costumes cover most of the body and include decorated wooden masks of animals (sometimes double-faced) and large bells attached to the belt.

 Around New Year and before Lent, the kukeri walk and dance through villages to scare away evil spirits with their costumes and the sound of their bells.

 They are also believed to provide a good harvest, health, and happiness to the village during the year.
</item 7>

<item 8>
Hericium
Hericium is a genus of edible mushrooms in the Hericiaceae family.

 Species in this genus are white and fleshy and grow on dead or dying wood; fruiting bodies resemble a mass of fragile icicle-like spines that are suspended
from either a branched supporting framework or from a tough, unbranched cushion of tissue.

 This distinctive structure has earned "Hericium" species a variety of common names—monkey's head, lion's mane, and bear's head are examples.

 Taxonomically, this genus was previously placed within the order Aphyllophorales, but recent molecular studies now place it in the Russulales.
</item 8>

<item 9>
The Saga of Gosta Berling
The Saga of Gosta Berling (Swedish: Gösta Berlings saga ) is a 1924 Swedish romantic drama film directed by Mauritz Stiller and released by AB Svensk
Filmindustri, starring Lars Hanson, Gerda Lundequist and Greta Garbo in her native break-out role on film.

 The film is based on the 1891 debut novel of the same name by the Swedish author and Nobel Prize winner Selma Lagerlöf.

 It is also known as Gosta Berling's Saga, The Story of Gosta Berling and The Atonement of Gosta Berling.
</item 9>

<item 10>
Almaz (mythical beast)
The almaz (Chechen: "almaz" or "hun-sag"; Adyghe: "almesti"), roughly translated as various "feral forest-man" or "stone spirit", is a mythical beast that is
considered to be an evil forest creature with magical powers residing in its hair that exists in Chechen and Ingush folk beliefs and Circassian folk beliefs.

 The first "attestation" of it in writing was by a Bavarian captive of the Mongols, but it is present in the national folklore of Chechens and Ingush and of
Circassians.

 The male almaz is said to be hairy and hideous, and have an axe embedded in its chest, while the female is very beautiful with large breasts and golden hair,
and has a "favorite pastime" of dancing naked at night under the moon.

 The almaz is said to have magical powers residing in its hair, but if the hair is removed or even grabbed, it may be rendered helpless.
</item 10>

<item 11>
Vörðr
In Norse mythology, a vǫrðr (pl.

 varðir or verðir — "warden," "watcher" or "caretaker") is a warden spirit, believed to follow from birth to death the soul ("hugr") of every person.

 In Old Swedish, the corresponding word is "varþer"; in modern Swedish "vård", and the belief in them remained strong in Scandinavian folklore up until the last
centuries.

 The English word '"wraith" is derived from "vǫrðr", while "" and "warden" are cognates.
</item 11>

<item 12>
Pukwudgie
A Pukwudgie also spelled Puk-Wudjie (another spelling, "Puck-wudj-ininee", is translated by Henry Schoolcraft as "little wild man of the woods that vanishes")
is a creature found in Delaware and Wampanoag folklore, sometimes said to be 2 to .
</item 12>

<item 13>
Barna Hedenhös
Barna Hedenhös (English: "The Hedenhös Children" ) is the name of a series of Swedish children's books in the 1950s written by Bertil Almqvist.

 The story is set in the Stone Age and follows the Hedenhös family.

 "Barna Hedenhös" is mostly known as a book series, but Almqvist also made an animated television series about the Hedenhös family that was broadcast on SVT in
1972.

 Additionally, Almqvist made a comic version of the Hedenhös books for the comic book "Tuff och Tuss" during the 1950s; the comic version later was remade for
the Pelle Svanslös children's comic book in the 1970s.
</item 13>

<item 14>
Scandinavian folklore
Scandinavian folklore or Nordic folklore is the folklore of Norway, Sweden, Finland, Denmark, Iceland and the Faroe Islands.
</item 14>

<item 15>
Scoliopus
Scoliopus, or fetid adderstongue, is a genus of plant within the Liliaceae family consisting of two species, "Scoliopus bigelovii" and "S. hallii."

 Both are found in deep shaded forests, primarily in the coastal counties of the western United States from central California to northern Oregon.

 The name ""Scoliopus"" derives from the Greek words "skolios" and "pous", meaning curved foot, a reference to the shape of the pedicel.

 Taxonomists believe that "Scoliopus" is closely related to "Calochortus", "Prosartes", "Streptopus" and "Tricyrtis", which all have creeping rhizomes as well
as styles that divide at the tip.
</item 15>

<item 16>
Rolf Dahlgren
Rolf Martin Theodor Dahlgren (7 July 1932 – 14 February 1987) was a Swedish-Danish botanist, professor at the University of Copenhagen from 1973 to his death.
</item 16>

<item 17>
Scanian dialect
Scanian (   ) is a closely related group of South Swedish dialects spoken in the province of Scania in southern Sweden.

 Scanian formed part of the old Scandinavian dialect continuum and are by most historical linguists considered to be an East Danish dialect group, but due to
the modern-era influence from Standard Swedish in the region and because traditional dialectology in the Scandinavian countries normally has not considered
isoglosses that cut across state borders, the Scanian dialects have normally been treated as a South Swedish dialect group in Swedish dialect research.

 However, many of the early Scandinavian linguists, including Adolf Noreen and G. Sjöstedt, classified it as "South Scandinavian", and some linguists, such as
Elias Wessén, also considered Old Scanian a separate language, classified apart from both Old Danish and Old Swedish.
</item 17>

<item 18>
Boscia foetida
Boscia foetida, commonly known as the stink shepherd's tree, is an evergreen shrub or tree that is native to the warmer and drier parts southern Africa.

 It is found in semi-desert and arid bushveld, and in the west it occurs commonly in areas which are otherwise sparsely wooded.

 It is known for the particularly unpleasant smell of its flowers which appear during early spring, to which its specific name "foetida" alludes.

 Its freshly cut wood likewise has an unpleasant smell, and has traditional medicinal and magical uses, for instance as a protection against lightning.
</item 18>

<item 19>
Spettekaka
Spettekaka or spettkaka ("spiddekaga" in native Scanian) is a local dessert of the southern parts of Sweden, chiefly in the province of Scania (Skåne) but also
in Halland.

 It is an important part of the Scanian culinary heritage.

 The name means "cake on a spit", and this describes the method of preparation: it is the Swedish variation on the spit cake.
</item 19>

<item 20>
Selkie (disambiguation)
A selkie is a mythological creature found in Faroese, Icelandic, Irish, and Scottish folklore.
</item 20>
=== END ITEM id=b91c2cb0a7d118ae ===
