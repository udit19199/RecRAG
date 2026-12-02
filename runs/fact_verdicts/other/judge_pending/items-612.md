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

This file has 4 items.

=== ITEM id=22956ece52394a69 ===
Gold sentences and facts:
Sentence 0: In vertebrates , the gallbladder is a small hollow organ where bile is stored and concentrated before it is released into the small intestine . In humans , the pear - shaped gallbladder lies beneath the liver , although the structure and position of the gallbladder can vary significantly among animal species . It receives and stores bile , produced by the liver , via the common hepatic duct , and releases it via the common bile duct into the duodenum , where the bile helps in the digestion of fats .
  Fact 0.0: In vertebrates, the gallbladder is a small hollow organ.
  Fact 0.1: In vertebrates, bile is stored in the gallbladder before it is released into the small intestine.
  Fact 0.2: In vertebrates, bile is concentrated in the gallbladder before it is released into the small intestine.
  Fact 0.3: In humans, the gallbladder is pear-shaped.
  Fact 0.4: In humans, the gallbladder lies beneath the liver.
  Fact 0.5: The structure and position of the gallbladder can vary significantly among animal species.
  Fact 0.6: The gallbladder receives bile produced by the liver via the common hepatic duct.
  Fact 0.7: The gallbladder stores bile produced by the liver via the common hepatic duct.
  Fact 0.8: The gallbladder releases bile via the common bile duct into the duodenum.
  Fact 0.9: Bile helps in the digestion of fats in the duodenum.

Retrieved items:
<item 1>
Gallbladder
doi : 10.1080 / 136518202753598726 . Jump up ^ Naganuma , S. ; Ishida , H. ; Konno , K. ; Hamashima , Y. ; Hoshino , T. ; Naganuma , H. ; Komatsuda , T. ;
Ohyama , Y. ; Yamada , N. ; Ishida , J. ; Masamune , O. ( March 6 , 2014 ) . `` Sonographic findings of anomalous position of the gallbladder '' . Abdominal
Imaging. 23 ( 1 ) : 67 -- 72 . doi : 10.1007 / s002619900287 . PMID 9437066 . Jump up ^ Meilstrup JW ; Hopper KD ; Thieme GA ( December 1991 ) . `` Imaging of
gallbladder variants '' . AJR Am J Roentgenol. 157 ( 6 ) : 1205 -- 8 . doi : 10.2214 / ajr. 157.6. 1950867 . PMID 1950867 .
</item 1>

<item 2>
Gallbladder
A large gallbladder may be able to felt in the abdomen . Liver function tests may be elevated , particularly involving GGT and ALP , with ultrasound and CT
scans being considered medical imaging investigations of choice . Cancer of the gallbladder is managed by removing the gallbladder , however As of 2010 the
prognosis remains poor . Cancer of the gallbladder may also be found incidentally after surgical removal of the gallbladder , with 1 - 3 % of cancers identified
in this way . Gallbladder polyps are mostly benign growths or lesions resembling growths that form in the gallbladder wall , and are only associated with cancer
when they are larger in size ( > 1 cm ) . Cholesterol polyps , often associated with cholesterolosis ( `` strawberry gallbladder '' , a change in the
gallbladder wall due to excess cholesterol. ) Such polyps often cause no symptoms and so are often detected in this way . Tests ( edit ) An ultrasound showing
the gallbladder ( central dark area ) with a large gallstone ( white circular area found near the middle ) .
</item 2>

<item 3>
Gallbladder
Gallbladder - Wikipedia Gallbladder This is the latest accepted revision , reviewed on 18 January 2018 . Jump to : navigation , search Gallbladder The
gallbladder sits beneath the liver . Details Precursor Foregut System Digestive system Artery Cystic artery Vein Cystic vein Nerve Celiac ganglia , Vagus nerve
Identifiers Latin Vesica biliaris , vesica fellea MeSH A03. 159.439 Dorlands / Elsevier 12383343 TA A05. 8.02. 001 FMA 7202 Anatomical terminology ( edit on
Wikidata ) In vertebrates , the gallbladder is a small hollow organ where bile is stored and concentrated before it is released into the small intestine . In
humans , the pear - shaped gallbladder lies beneath the liver , although the structure and position of the gallbladder can vary significantly among animal
species . It receives and stores bile , produced by the liver , via the common hepatic duct , and releases it via the common bile duct into the duodenum , where
the bile helps in the digestion of fats .
</item 3>

<item 4>
Gallbladder
It may be removed because of recurrent gallstones , and is considered an elective procedure . A cholecystectomy may be an open procedure , or one conducted by
laparoscopy . In the surgery , the gallbladder is removed from the neck to the fundus , and so bile will drain directly from the liver into the biliary tree .
About 30 percent of patients may experience some degree of indigestion following the procedure , although severe complications are much rarer . About 10 percent
of surgeries lead to a chronic condition of postcholecystectomy syndrome . Cancer ( edit ) Main article : Gallbladder carcinoma Cancer of the gallbladder is
uncommon and mostly occurs in later life . When cancer occurs , it is mostly of the glands lining the surface of the gallbladder ( adenocarcinoma ) . Gallstones
are thought to be linked to the formation of cancer , and other risk factors include large ( > 1 cm ) gallbladder polyps and having a highly calcified ``
porcelain '' gallbladder . Cancer of the gallbladder can cause attacks of biliary pain , yellowing of the skin ( jaundice ) , and weight loss .
</item 4>

<item 5>
Gallbladder
Society and Culture ( edit ) To have ' gall ' is associated with bold behaviour , whereas to have ' bile ' is associated with bitterness . In the Chinese
language , the gallbladder ( Chinese : 膽 ) is associated with courage and a myriad of related idioms , including using terms such as `` a body completely ( of )
gall '' ( Chinese : 渾身 是 膽 ) to describe a brave person , and `` single gallbladder hero '' ( Chinese : 孤膽 英雄 ) to describe a lone hero . In the Zangfu theory
of Chinese medicine , the gallbladder not only has a digestive role , but is seen as the seat of decision - making . Other animals ( edit ) Most vertebrates
have gallbladders , but the form and arrangement of the bile ducts may vary considerably . In many species , for example , there are several separate ducts
running to the intestine , rather than the single common bile duct found in humans . Several species of mammals ( including horses , deer , rats , and laminoids
) , several species of birds , lampreys and all invertebrates lack a gallbladder altogether .
</item 5>

<item 6>
Gallbladder
This sits on a thin layer of connective tissue , the lamina propria . The mucosa is curved and collected into tiny outpouchings called rugae . A muscular layer
sits beneath the mucosa . This is formed by smooth muscle , with fibres that lie in longitudinal , oblique and transverse directions , and are not arranged in
separate layers . The muscle fibres here contract to expel bile from the gallbladder . A distinctive feature of the gallbladder is the presence of Rokitansky --
Aschoff sinuses , deep outpouchings of the mucosa that can extend through the muscular layer . The muscular layer is surrounded by a layer of connective and fat
tissue . The outer layer of the fundus of gallbladder , and the surfaces not in contact with the liver , are covered by a thick serosa , which is exposed to the
peritoneum . The serosa contains blood vessels and lymphatics . The surfaces in contact with the liver are covered in connective tissue . Variation ( edit ) The
gallbladder varies in size , shape , and position between different people .
</item 6>

<item 7>
Gallbladder
In adults , the gallbladder measures approximately 7 to 10 centimetres ( 2.8 to 3.9 inches ) in length and 4 centimetres ( 1.6 in ) in diameter when fully
distended . The gallbladder has a capacity of about 50 millilitres ( 1.8 imperial fluid ounces ) . The gallbladder is shaped like a pear , with its tip opening
into the cystic duct . The gallbladder is divided into three sections : the fundus , body , and neck . The fundus is the rounded base , angled so that it faces
the abdominal wall . The body lies in a depression in the surface of the lower liver . The neck tapers and is continuous with the cystic duct , part of the
biliary tree . The gallbladder fossa , against which the fundus and body of the gallbladder lie , is found beneath the junction of hepatic segments IVB and V .
The cystic duct unites with the common hepatic duct to become the common bile duct .
</item 7>

<item 8>
Gallbladder
The debate whether surgical removal of the gallbladder or simply gallstones was preferred was settled in the 1920s , with consensus that removal of the
gallbladder was preferred . It was only in the mid and late parts of the twentieth century that medical imaging techniques such as use of contrast medium and CT
scans were used to view the gallbladder . The first laparoscopic cholecystectomy performed by Erich Mühe of Germany in 1985 , although French surgeons Phillipe
Mouret and Francois Dubois are often credited for their operations in 1987 and 1988 respectively . See also ( edit ) Medicine portal Enterohepatic circulation
References ( edit ) Jump up ^ Ginsburg , Ph. D. , J.N. ( August 22 , 2005 ) . `` Control of Gastrointestinal Function '' . In Thomas M. Nosek , Ph. D.
Gastrointestinal Physiology . Essentials of Human Physiology . Augusta , Georgia , United State : Medical College of Georgia . pp. p. 30 . Archived from the
original on April 1 , 2008 .
</item 8>

<item 9>
Gallbladder
( hide ) Anatomy of the liver , pancreas and biliary tree Liver Bare area Cantlie line Ligamentum venosum Porta hepatis Round ligament Lobes of liver Caudate
Quadrate Fibrous capsule of Glisson Perisinusoidal space Liver sinusoid Periportal space Portal triad Lobules of liver Liver segment Microanatomy Hepatocyte
Hepatic stellate cell Kupffer cell Biliary tract Bile ducts Intrahepatic bile ducts Bile canaliculus Canals of Hering Interlobular Left hepatic duct Right
hepatic duct Common hepatic duct Gallbladder Cystic duct Common bile duct Ampulla of Vater Sphincter of Oddi Cells Cholecystocyte Pancreas Gross Tail Body Neck
Head ( Uncinate process ) Ducts main accessory Microanatomy Pancreatic islets Centroacinar cell Stellate cell GND : 4071544 - 9 NDL : 00572670 Retrieved from ``
https://en.wikipedia.org/w/index.
</item 9>

<item 10>
Gallbladder
The cystic duct unites with the common hepatic duct to become the common bile duct . At the junction of the neck of the gallbladder and the cystic duct , there
is an out - pouching of the gallbladder wall forming a mucosal fold known as `` Hartmann 's pouch '' . Microanatomy ( edit ) Micrograph of a normal gallbladder
wall . H&E stain . The gallbladder wall is composed of a number of layers . The gallbladder wall 's innermost surface is lined by a single layer of columnar
cells with a brush border of microvilli , very similar to intestinal absorptive cells . Underneath the epithelium is an underlying lamina propria , a muscular
layer , an outer perimuscular layer and serosa . Unlike elsewhere in the intestinal tract , the gallbladder does not have a muscularis mucosae , and the
muscular fibres are not arranged in distinct layers . The mucosa , the inner portion of the gallbladder wall , consists of a lining of a single layer of
columnar cells , with cells possessing small hair - like attachments called microvilli .
</item 10>

<item 11>
Gallbladder
PMID 7482221 . Jump up ^ Segura - Sampedro , JJ ; Navarro - Sánchez , A ; Ashrafian , H ; Martínez - Isla , A ( February 2015 ) . `` Laparoscopic approach to
the intrahepatic gallbladder . A case report '' . Revista espanola de enfermedades digestivas : organo oficial de la Sociedad Espanola de Patologia Digestiva.
107 ( 2 ) : 122 -- 3 . PMID 25659400 . Archived from the original on March 4 , 2016 . Jump up ^ Dhulkotia , A ; Kumar , S ; Kabra , V ; Shukla , HS ( March 1 ,
2002 ) . `` Aberrant gallbladder situated beneath the left lobe of liver '' . HPB. 4 ( 1 ) : 39 -- 42 . doi : 10.1080 / 136518202753598726 .
</item 11>

<item 12>
Gallbladder
5 ( 1 ) : 89 -- 94 . Books editor - in - chief , Susan Standring ; section editors , Neil R. Borley ; et al. ( 2008 ) . Gray 's anatomy : the anatomical basis
of clinical practice ( 40th ed . ) . London : Churchill Livingstone . ISBN 978 - 0 - 8089 - 2371 - 8 . CS1 maint : Explicit use of et al. ( link ) CS1 maint :
Multiple names : authors list ( link ) CS1 maint : Extra text : authors list ( link ) External links ( edit ) Wikimedia Commons has media related to Gallbladder
. Diagram of Human Stomach and Gallbladder -- Human Anatomy Online dd , MyHealthScore.com . ( hide ) Anatomy of the liver ,
</item 12>

<item 13>
Gallbladder
Rarely , two or even three gallbladders may coexist , either as separate bladders draining into the cystic duct , or sharing a common branch that drains into
the cystic duct . Additionally , the gallbladder may fail to form at all . Gallbladders with two lobes separated by a septum may also exist . These
abnormalities are not likely to affect function and are generally asymptomatic . The location of the gallbladder in relation to the liver may also vary , with
documented variants including gallbladders found within , above , on the left side of , behind , and detached or suspended from the liver . Such variants are
very rare : from 1886 to 1998 , only 110 cases of left - lying liver , or less than one per year , were reported in scientific literature . An anatomical
variation can occur , known as a Phrygian cap , which is an innocuous fold in the fundus , named after its resemblance to the Phrygian cap . Development ( edit
) The gallbladder develops from an endodermal outpouching of the embryonic gut tube .
</item 13>

<item 14>
Gallbladder
Function ( edit ) 1 . Bile ducts : 2 . Intrahepatic bile ducts , 3 . Left and right hepatic ducts , 4 . Common hepatic duct , 5 . Cystic duct , 6 . Common bile
duct , 7 . Ampulla of Vater , 8 . Major duodenal papilla 9 . Gallbladder , 10 -- 11 . Right and left lobes of liver . 12 . Spleen . 13 . Esophagus. 14 . Stomach
. 15 . Pancreas : 16 . Accessory pancreatic duct , 17 . Pancreatic duct . 18 . Small intestine : 19 . Duodenum , 20 . Jejunum 21 -- 22 . Right and left kidneys
. The front border of the liver has been lifted up ( brown arrow ) . The main purpose of the gallbladder is to store bile , also called gall , needed for the
digestion of fats in food .
</item 14>

<item 15>
Gallbladder
Early in development , the human embryo has three germ layers and abuts an embryonic yolk sac . During the second week of embryogenesis , as the embryo grows ,
it begins to surround and envelop portions of this sac . The enveloped portions form the basis for the adult gastrointestinal tract . Sections of this foregut
begin to differentiate into the organs of the gastrointestinal tract , such as the esophagus , stomach , and intestines . During the fourth week of
embryological development , the stomach rotates . The stomach , originally lying in the midline of the embryo , rotates so that its body is on the left . This
rotation also affects the part of the gastrointestinal tube immediately below the stomach , which will go on to become the duodenum . By the end of the fourth
week , the developing duodenum begins to spout a small outpouching on its right side , the hepatic diverticulum , which will go on to become the biliary tree .
Just below this is a second outpouching , known as the cystic diverticulum , that will eventually develop into the gallbladder . Function ( edit ) 1 .
</item 15>

<item 16>
Gallbladder
The gallbladder can be affected by gallstones , formed by material that can not be dissolved -- usually cholesterol or bilirubin , a product of haemoglobin
breakdown . These may cause significant pain , particularly in the right upper corner of the abdomen , and are often treated with removal of the gallbladder
called a cholecystectomy . Cholecystitis , inflammation of the gallbladder , has a wide range of causes , including result from the impaction of gallstones ,
infection , and autoimmune disease . Contents ( hide ) 1 Structure 1.1 Microanatomy 1.2 Variation 1.3 Development 2 Function 3 Clinical significance 3.1
Gallstones 3.2 Inflammation 3.3 Gallbladder removal 3.4 Cancer 3.5 Tests 4 Society and culture 5 Other animals 6 History 7 See also 8 References 9 External
links Structure ( edit ) The gallbladder is a hollow organ that sits in a shallow depression below the right lobe of the liver , that is grey - blue in life .
</item 16>

<item 17>
Gallbladder
Produced by the liver , bile flows through small vessels into the larger hepatic ducts and ultimately though the cystic duct ( parts of the biliary tree ) into
the gallbladder , where it is stored . At any one time , 30 to 60 millilitres ( 1.0 to 2.0 US fl oz ) of bile is stored within the gallbladder . When food
containing fat enters the digestive tract , it stimulates the secretion of cholecystokinin ( CCK ) from I cells of the duodenum and jejunum . In response to
cholecystokinin , the gallbladder rhythmically contracts and releases its contents into the common bile duct , eventually draining into the duodenum . The bile
emulsifies fats in partly digested food , thereby assisting their absorption . Bile consists primarily of water and bile salts , and also acts as a means of
eliminating bilirubin , a product of hemoglobin metabolism , from the body . The bile that is secreted by the liver and stored in the gallbladder is not the
same as the bile that is secreted by the gallbladder .
</item 17>

<item 18>
Human digestive system
The production of CCK ( by endocrine cells of the duodenum ) is stimulated by the presence of fat in the duodenum . It is divided into three sections , a fundus
, body and neck . The neck tapers and connects to the biliary tract via the cystic duct , which then joins the common hepatic duct to form the common bile duct
. At this junction is a mucosal fold called Hartmann 's pouch , where gallstones commonly get stuck . The muscular layer of the body is of smooth muscle tissue
that helps the gallbladder contract , so that it can discharge its bile into the bile duct . The gallbladder needs to store bile in a natural , semi-liquid form
at all times . Hydrogen ions secreted from the inner lining of the gallbladder keep the bile acidic enough to prevent hardening . To dilute the bile , water and
electrolytes from the digestion system are added . Also , salts attach themselves to cholesterol molecules in the bile to keep them from crystallising . If
there is too much cholesterol or bilirubin in the bile , or if the gallbladder does n't empty properly the systems can fail .
</item 18>

<item 19>
Gallbladder
During gallbladder storage of bile , it is concentrated by removal of some water and electrolytes . This is through the active transport of sodium ions across
the epithelium of the gallbladder , which creates an osmotic pressure that also causes water and other electrolytes such as chloride to be reabsorbed . Clinical
significance ( edit ) Main article : Gallbladder disease Gallstones ( edit ) Main article : Gallstones Gallstones form when the bile is saturated , usually with
either cholesterol or bilirubin . Most gallstones do not cause symptoms , with stones either remaining in the gallbladder or passed along the biliary system .
When symptoms occur , severe `` colicky '' pain in the upper right part of the abdomen is often felt . If the stone blocks the gallbladder , inflammation known
as cholecystitis may result . If the stone lodges in the biliary system , jaundice may occur ; and if the stone blocks the pancreatic duct , then pancreatitis
may occur . Gallstones are diagnosed using ultrasound . When a symptomatic gallstone occurs , it is often managed by waiting it to be passed naturally .
</item 19>

<item 20>
Gallbladder
The bile from several species of bears is used in Traditional Chinese medicine ; bile bears are kept alive in captivity while their bile is painfully extracted
, in an industry characterized by animal cruelty . History ( edit ) Depictions of the gallbladder and biliary tree are found in Babylonian models found from
2000 BCE , and in ancient Etruscan model from 200 BCE , with models associated with divine worship . Diseases of the gallbladder have affected humans since
antiquity , with gallstones found in the mummy of Princess Amenen of Thebes dating to 1500 BCE . Some historians believe the death of Alexander the Great may
have been associated with an acute episode of cholecystitis . The existence of the gallbladder has been noted since the 5th century , but it is only relatively
recently that the function and the diseases of the gallbladder has been documented , particularly in the last two centuries . The first descriptions of
gallstones appear to have been in the Renaissance , perhaps because of the low incidence of gallstones in earlier times owing to a diet with more cereals and
vegetables , and less meat .
</item 20>
=== END ITEM id=22956ece52394a69 ===

=== ITEM id=5c4055f283fa5d6f ===
Gold sentences and facts:
Sentence 0: The story in the book takes place in Tulsa , Oklahoma , in 1965 , but this is never explicitly stated in the book .
  Fact 0.0: The story in the book takes place in Tulsa, Oklahoma.
  Fact 0.1: The story in the book takes place in 1965.
  Fact 0.2: The book never explicitly states that the story takes place in 1965.

Retrieved items:
<item 1>
The Outsiders (novel)
The story is told in first - person perspective by teenaged protagonist Ponyboy Curtis . The story in the book takes place in Tulsa , Oklahoma , in 1965 , but
this is never explicitly stated in the book . A film adaptation was produced in 1983 , and a little - known short - lived television series appeared in 1990 ,
picking up where the movie left off . A stage adaptation was written by Christopher Sergel and published in 1990 . Contents ( hide ) 1 Plot summary 2 Major
characters 2.1 Greasers 2.2 Socs 2.3 Other characters 3 Controversy 4 See also 5 References 6 Bibliography 7 External links Plot summary Ponyboy Curtis , a
teenaged member of a loose gang of `` greasers '' , is leaving a movie theater when he is jumped by `` Socs '' , the greasers ' rival gang . Several greasers ,
including Ponyboy 's two older brothers -- the paternal Darry and the popular Sodapop -- come to his rescue .
</item 1>

<item 2>
The Outsiders (novel)
After some heated talk , Ponyboy spits at the Socs , prompting them to try to drown him in a nearby fountain , but Johnny stabs Bob , killing him and dispersing
the Socs . Terrified of what to do next , Ponyboy and Johnny rush to find Dally , who gives them money and a loaded gun , directing them to hide in an abandoned
church in Windrixville . During their stay there , Pony cuts and dyes his hair as a disguise , reads Gone with the Wind to Johnny , and , upon viewing a
beautiful sunrise , recites the poem `` Nothing Gold Can Stay '' by Robert Frost . Days later , Dally comes to check on them , revealing that violence between
the greasers and Socs has escalated since Bob 's death into all - out city - wide warfare , with Cherry acting out of guilt as a spy for the greasers . Johnny
decides to turn himself in and Dally agrees to take the boys back home . As they attempt to leave , they notice the church has caught fire and several local
schoolchildren have become trapped inside .
</item 2>

<item 3>
The Outsiders (novel)
The greasers run inside the burning church to save the children , but Ponyboy is rendered unconscious by the fumes . At the hospital he discovers that he and
Dally are not badly injured , but a piece of the church roof fell on Johnny and broke his back . Sodapop and Darry come to the hospital ; Darry breaks down and
cries . Ponyboy then realizes that Darry cares about him , and is only hard on Ponyboy because he loves him and cares about his future . The following morning
the newspapers declare Pony and Johnny heroes , but Johnny will be charged with manslaughter for Bob 's death . Two - Bit tells them that the greaser -- Soc
rivalry is to be settled in a final rumble . Ponyboy and Two - Bit are approached by a Soc named Randy , Bob 's best friend , who expresses remorse for his
involvement in the gang war , lacks confidence about the rumble ending the feud , and says he will not participate . Later , Ponyboy visits Johnny at the
hospital , where he is in critical condition . On their way home , Pony spots Cherry and they talk .
</item 3>

<item 4>
The Outsiders (novel)
Ponyboy returns to school , but his grades drop . Although he is failing English , his teacher , Mr. Syme , says he will pass him if he writes a decent theme .
In the copy of Gone with the Wind that Johnny gave him before dying , Ponyboy finds a note from Johnny describing how he will die proudly after saving the kids
from the fire . Johnny also urges Ponyboy to `` stay gold '' . Ponyboy decides to write his English assignment about the recent events , and begins his essay
with the opening line of the novel : `` When I stepped out into the bright sunlight from the darkness of the movie house , I had only two things on my mind :
Paul Newman and a ride home ... '' Major Characters Greasers Ponyboy Curtis : Narrator and the youngest Curtis brother , 14 years old , who gets good grades and
runs track . Sodapop Curtis : The middle Curtis brother , 16 years old , a high school dropout who works at a gas station . Darrel `` Darry '' Curtis : The
oldest of the Curtis brothers , 20 years old , who has been caring for his brothers since their parents died in a car crash .
</item 4>

<item 5>
The Outsiders (novel)
The Outsiders ( novel ) - wikipedia The Outsiders ( novel ) Jump to : navigation , search The Outsiders First hardcover edition , 1967 Author S.E. Hinton Cover
artist Robert Hunt Country United States Language English Genre Young adult fiction Publisher Viking Press , Dell Publishing Publication date April 24 , 1967
Media type Print ( hardcover , paperback ) , Audiobook Pages 192 ISBN 0 - 670 - 53257 - 6 OCLC 64396432 Followed by That Was Then , This Is Now The Outsiders is
a coming - of - age novel by S.E. Hinton , first published in 1967 by Viking Press . Hinton was 15 when she started writing the novel , but did most of the work
when she was 16 and a junior in high school . Hinton was 18 when the book was published . The book details the conflict between two rival gangs divided by their
socioeconomic status : the working - class `` greasers '' and the upper - class `` Socs '' ( pronounced / ˈsoʊʃɪz / -- short for Socials ) .
</item 5>

<item 6>
The Outsiders (novel)
Jump up ^ Cummings , Siena ( 2017 ) . `` ( www.standard.net/TX/2017/09/24/After-50-years-Outsiders After 50 years , ' Outsiders ' continues to ' stay gold ' ) .
'' Standard - Examiner . Ogden Publishing Corporation . Bibliography Hinton , S.E. ( 1997 ) . The Outsiders . New York : SPEAK . ISBN 9780140385724 . External
links S.E. Hinton 's Website `` ' The Outsiders ' : 40 Years Later '' By Dale Peck The New York Times September 23 , 2007 S.E. Hinton Books The Outsiders Rumble
Fish That Was Then , This Is Now Tex Taming the Star Runner Hawkes Harbor Some of Tim 's Stories Big David , Little David The Puppy Sister Books I Love Best
Yearly : Older Readers Award The Secret Diary of Adrian Mole , Aged 133⁄4 by Sue Townsend ( 1990 ) The Outsiders by S.E. Hinton ( 1991 ) Where 's Wally ?
</item 6>

<item 7>
The Outsiders (novel)
He is the unofficial leader of the gang . Johnny Cade : Ponyboy 's best friend , 16 years old , who is extremely quiet and lives with his alcoholic and abusive
mother and father . Dallas `` Dally '' Winston : The roughest of the greasers , who lived on the streets of New York City for three years . Keith `` Two - Bit
'' Mathews : A wise - cracking kleptomaniac . Steve Randle : Sodapop 's best friend since grade school . Timothy `` Tim '' Shepard : Leader of another greaser
gang : an organized downtown one . Sandy : Sodapop 's girlfriend . Socs Sherri `` Cherry '' Valance : Bob 's girlfriend , attends the same high school as
Ponyboy . Robert `` Bob '' Sheldon : Cherry 's boyfriend who is stabbed and killed by Johnny . Randy Adderson : A friend of Bob 's and Marcia 's boyfriend .
Marcia : Cherry 's best friend and Randy 's girlfriend . David : A member of Bob and Randy 's gang who attempted to drown Ponyboy in the fountain .
</item 7>

<item 8>
The Outsiders (novel)
The next night , Ponyboy and two greaser friends , the hardened Dally and the quiet Johnny , meet Cherry and Marcia , a pair of Soc girls , at a drive - in
movie theater . Cherry spurns Dally 's rude advances , but Ponyboy ends up speaking civilly with Cherry , emotionally connecting with a Soc for the first time
in his life . Afterward , Ponyboy , Johnny , and their wisecracking friend Two - Bit begin to walk Cherry and Marcia home , when they are stopped by Cherry 's
boyfriend Bob , who badly beat up Johnny a few months back . Bob and the greasers exchange taunts , but Cherry prevents a fight by willingly leaving with Bob .
Ponyboy gets home at two in the morning , enraging Darry until he suddenly slaps Ponyboy . Ponyboy runs out the door and meets up with Johnny , expressing his
anger at Darry 's increasing coldness in the wake of his parents ' recent deaths in a car crash . Ponyboy and Johnny wander into a park , where Bob and four
other Socs surround them .
</item 8>

<item 9>
The Outsiders (novel)
On their way home , Pony spots Cherry and they talk . Cherry says she is unwilling to visit Johnny in the hospital because he killed her boyfriend . Pony calls
her a traitor , but after explaining herself , they end on good terms . After escaping the hospital , Dally shows up just in time for the rumble . The greasers
win the brutal fight . Afterward , Pony and Dally hurry back to the hospital to see Johnny , but he dies moments later and a maniacal Dally runs out of the room
. Pony returns home that night feeling confused and disoriented . Dally calls the house to say that he has robbed a store and is running from the police . The
greasers find Dally deliberately pointing an unloaded gun at the police , causing them to shoot and kill him . Overwhelmed , Ponyboy faints and is sick in bed
for several days due to the resulting concussion . When the hearing finally comes , the judge frees Ponyboy from responsibility for Bob 's death and allows Pony
to remain at home with Darry and Soda . Ponyboy returns to school , but his grades drop .
</item 9>

<item 10>
The Outsiders (novel)
Paul Holden : A former friend of Darry 's . Other Characters Jerry Wood : The schoolteacher responsible for the children who were in the seemingly abandoned
church . Mr. Syme : Ponyboy 's English teacher who assigns him a theme to write that becomes the story of the novel itself . Controversy The Outsiders was a
controversial book at the time of its publication ; it is still currently challenged and debated . It was ranked # 38 on the American Library Association 's Top
100 Most Frequently Challenged Books of 1990 -- 1999 . This book has been banned from some schools and libraries because of the portrayal of gang violence ,
underage smoking and drinking , strong language / slang , and family dysfunction . However , in many U.S. schools , the book is part of the English curriculum
at the middle - or high - school level . See also The Outsiders House Museum References Jump up ^ Hinton , S.E. ( 2005 ) ( 1977 ) . `` speaking with S.E. Hinton
'' . The Outsiders . Speak / Penguin Putnam . p. 162 .
</item 10>
=== END ITEM id=5c4055f283fa5d6f ===

=== ITEM id=e371ef82396d9c7c ===
Gold sentences and facts:
Sentence 0: Hayley Nichole Williams (born December 27, 1988) is an American singer, songwriter and musician.
  Fact 0.0: Hayley Nichole Williams was born on December 27, 1988.
  Fact 0.1: Hayley Nichole Williams is an American singer.
  Fact 0.2: Hayley Nichole Williams is an American songwriter.
  Fact 0.3: Hayley Nichole Williams is an American musician.
Sentence 1:  The band consists of Hayley Williams, Zac Farro and Taylor York.
  Fact 1.0: The band consists of Hayley Williams.
  Fact 1.1: The band consists of Zac Farro.
  Fact 1.2: The band consists of Taylor York.
Sentence 2: Terrence Lee Glaze (born November 29, 1964, Columbus), known as Terry Lee, is a Texas-raised singer and guitarist who is most known for his work in American heavy metal bands Lord Tracy and Pantera.
  Fact 2.0: Terrence Lee Glaze was born on November 29, 1964, in Columbus.
  Fact 2.1: Terrence Lee Glaze is known as Terry Lee.
  Fact 2.2: Terry Lee is a Texas-raised singer.
  Fact 2.3: Terry Lee is a Texas-raised guitarist.
  Fact 2.4: Terry Lee is most known for his work in the American heavy metal band Lord Tracy.
  Fact 2.5: Terry Lee is most known for his work in the American heavy metal band Pantera.

Retrieved items:
<item 1>
Hayley Williams
Hayley Nichole Williams (born December 27, 1988) is an American singer, songwriter and musician.

 She serves as the lead vocalist, primary songwriter and occasional keyboardist of the rock band Paramore.

 The band was formed in 2004 by Josh Farro, Zac Farro, Jeremy Davis and Williams.

 The band consists of Hayley Williams, Zac Farro and Taylor York.

 The band has five studio albums: "All We Know Is Falling" (2005), "Riot!

" (2007), "Brand New Eyes" (2009), "Paramore" (2013) and "After Laughter" (2017).
</item 1>

<item 2>
Jason White (musician)
Jason White (born November 11, 1973) is an American musician, best known as the current touring guitarist for the American punk rock band Green Day.

 He has played as a touring member of Green Day since 1999.

 However, in 2012, he was promoted to being an official member of the band before demoting himself back to his touring guitarist role in 2016.

 He is also the guitarist/vocalist for the Californian punk band Pinhead Gunpowder, lead guitarist/lead vocalist for California, and co-founder of Adeline
Records alongside Billie Joe Armstrong.
</item 2>

<item 3>
Kate McTell
Kate McTell (born Ruthy Kate Williams; August 22, 1911 – October 3, 1991) was an American blues musician and nurse from Jefferson County, Georgia.

 She is known primarily as the former wife of the blues musician Blind Willie McTell, whom she accompanied vocally on several recordings.

 She may have recorded as Ruby Glaze, but there is some uncertainty about whether she and Glaze were the same person, despite the fact that she claimed to be
Glaze.
</item 3>

<item 4>
Zac Farro
Zachary Wayne "Zac" Farro (born June 4, 1990) is an American musician and drummer of the rock band Paramore.

 He is also the younger brother of Josh Farro, who is Paramore's former lead guitarist and backing vocalist.

 After he and his brother exited Paramore in 2010, Josh formed a band named Novel American, which Zac was also a part of.

 Zac is currently the sole member of the band HalfNoise.

 Farro rejoined Paramore on February 2, 2017.
</item 4>

<item 5>
Terry Ray (actor)
He wrote and starred in two more shows at the Dorothy Chandler Pavilion, one co-starring Amanda Bynes and the other Hilary Duff.

<br><br>Terry is also the voice of the "Gaydar Gun", a spinoff toy from the film Gaydar.
</item 5>

<item 6>
Carly Gullickson
Carly Gullickson (born November 26, 1986) is a former American professional tennis player.
</item 6>

<item 7>
List of songs recorded by Paramore
American rock band Paramore have recorded songs for five studio albums, a box set, an extended play and two soundtrack albums.

 In 2002, at age 13, vocalist Hayley Williams moved to Franklin, Tennessee, where she met brothers Josh Farro and Zac Farro.

 The band was officially formed by Josh Farro (lead guitar and backing vocals), Zac Farro (drums), Jeremy Davis (bass guitar) and Williams (lead vocals) in
2004, with the later addition of Williams' neighbor Jason Bynum (rhythm guitar).

 In 2005, Paramore signed with the New York City-based Fueled by Ramen and released their debut album entitled "All We Know Is Falling" that year.

 Three singles were released to promote the album.
</item 7>

<item 8>
Joe Gooch
Joe Gooch (born 3 May 1977) was Ten Years After's most recent lead vocalist and lead guitarist.
</item 8>

<item 9>
Florence Welch
Florence Leontine Mary Welch (born 28 August 1986) is an English musician, singer and songwriter, best known as the vocalist of indie rock band Florence and the
Machine.
</item 9>

<item 10>
Hugh Whitaker
Hugh Whitaker (born 18 May 1961) is an English musician and the former drummer for the British indie rock band The Housemartins.

 He replaced original drummer Chris Lang and drummed for the band's first album, "London 0 Hull 4", and its attendant single releases.

 He left the band before the recording of their second album, "The People Who Grinned Themselves to Death".

 Whitaker left the band on amicable terms and even participated in the promotional video for the band's first single without him, "Five Get Over Excited",
wherein he was kidnapped by his replacement, Dave Hemingway, and locked in a hessian sack.
</item 10>

<item 11>
Billie Joe Armstrong
Billie Joe Armstrong (born February 17, 1972) is an American musician, singer, songwriter and actor who is best known as the lead vocalist, primary songwriter,
and guitarist of the punk rock band Green Day, which he co-founded with Mike Dirnt.

 He is also a guitarist and vocalist for the punk rock band Pinhead Gunpowder and provides lead vocals for Green Day's side projects Foxboro Hot Tubs and The
Network.
</item 11>

<item 12>
Terry Glaze
Terrence Lee Glaze (born November 29, 1964, Columbus), known as Terry Lee, is a Texas-raised singer and guitarist who is most known for his work in American
heavy metal bands Lord Tracy and Pantera.
</item 12>

<item 13>
Sunshine Becker
Sunshine Becker (born Sunshine Flower Garcia on July 1, 1972) is an American singer who performed backing vocals for the band Furthur.

 Despite her maiden name, Garcia, she is not related to Jerry Garcia, an incorrect assumption made by some because of her involvement with Furthur, a
post-Garcia incarnation of the Grateful Dead.

 Similarly, despite her first name, Sunshine, she is not to be confused with Sunshine Kesey, daughter of Ken Kesey and Carolyn Adams (aka Mountain Girl or MG),
Jerry Garcia's second wife.
</item 13>

<item 14>
Paramore
Paramore is an American rock band from Franklin, Tennessee, formed in 2004.

 The band currently consists of lead vocalist Hayley Williams, guitarist Taylor York and drummer Zac Farro.
</item 14>

<item 15>
Stay the Night (Zedd song)
"Stay the Night" is a song by Russian-German electronic dance music producer Zedd, from the deluxe edition (2013) of his debut studio album, "Clarity " (2012).

 It features vocals from Hayley Williams, the lead singer of American rock group Paramore.

 The song was written by Zedd, Williams, Benjamin Eli Hanna, and Carah Faye.

 "Stay the Night" was released to digital retailers on September 10, 2013, by Interscope Records as the lead single off the deluxe edition of "Clarity", and the
fourth overall single from the album.
</item 15>

<item 16>
Terry Ray (actor)
Terry Ray (born February 12, 1961) is an American actor, screenwriter, and producer.

 Some of his work includes "Gaydar" and "Cost of Living" (2009).

 Ray is the creator and writer of "here!

 TV"'s sitcom "From Here on OUT", the first original gay sitcom created by a gay network.

 Terry stars in the sitcom, along with Juliet Mills, Suzanne Whang and T.J. Hoban.

<br><br>Terry Ray's 1987 appearance on Scrabble (game show) is noted as number 3 in the "10 Great Gay Moments in Game Show History", after Charles Nelson Reilly
and Paul Lynde.

 In the same appearance, Terry was also named as one of the "5 Weirdest Game Show Contestants Ever", by Movieline.

<br><br>Terry’s first professional writing job was the stage performance “Hollywood Goes Classical" at the venerable Dorothy Chandler Pavilion starring Mickey
Rooney, Michael York, Dean Jones, Rhonda Fleming and several other classic film stars.
</item 16>

<item 17>
Richard Hawley
Richard Willis Hawley (born 17 January 1967) is an English guitarist, singer-songwriter and producer.

 After his first band Treebound Story (formed while he was still at school) broke up, Hawley found success as a member of Britpop band Longpigs in the 1990s.

 After that group broke up in 2000, he later joined the band Pulp, led by his friend Jarvis Cocker, for a short time.

 As a solo musician, Hawley has released seven studio albums.

 He has been nominated for a Mercury prize twice and once for a Brit Award.

 He has collaborated with Lisa Marie Presley, Arctic Monkeys, Manic Street Preachers and Paul Weller.
</item 17>

<item 18>
Billy Corgan
William Patrick "Billy" Corgan Jr. (born March 17, 1967) is an American musician, songwriter, producer, poet, and entrepreneur.

 He is best known as the lead singer, primary songwriter, guitarist, and sole permanent member of The Smashing Pumpkins.

 Formed by Corgan and guitarist James Iha in Chicago, Illinois, in 1988, the band quickly gained steam with the addition of bassist D'arcy Wretzky and drummer
Jimmy Chamberlin.

 Strong album sales and large-scale tours propelled the band's increasing fame in the 1990s until their break-up in 2000.

 Corgan started a new band called Zwan, and after their quick demise, he released a solo album ("TheFutureEmbrace") and a collection of poetry ("Blinking with
Fists") before setting his sights on reforming Smashing Pumpkins.
</item 18>

<item 19>
Hayley Williams (ice hockey)
Hayley Williams (born June 3, 1990) is an American professional ice hockey player for the Brampton Thunder of the Canadian Women's Hockey League (CWHL).

 Williams has previously played for the Buffalo Beauts in the National Women's Hockey League (NWHL).
</item 19>

<item 20>
Tony Hiller
Anthony Toby "Tony" Hiller (born 30 July 1927) is a British songwriter.

 He began his musical career as a member of the song and dance duo The Hiller Brothers, sharing the stage with his brother Irving.

 The Hiller Brothers appeared with many artists of the time including Alma Cogan, Tommy Cooper, Val Doonican, Matt Monro, The Shadows, Bernard Manning, Kathy
Kirby, Roger Whittaker, Rip Taylor, Gene Vincent, Lance Percival, Tessie O'Shea, Frank Ifield, Deep River Boys, The Dallas Boys, Clark Brothers, Paul Melba and
Ray Burns.
</item 20>
=== END ITEM id=e371ef82396d9c7c ===

=== ITEM id=93da45423576cb5f ===
Gold sentences and facts:
Sentence 0: In Moulmein , the narrator -- Orwell , writing in the first person -- is a police officer during a period of intense anti-European sentiment . Although his intellectual sympathies lie with the Burmese , his official role makes him a symbol of the oppressive imperial power . As such , he is subjected to constant baiting and jeering by the local people .
  Fact 0.0: In Moulmein, the narrator is a police officer.
  Fact 0.1: The narrator is Orwell.
  Fact 0.2: Orwell writes in the first person.
  Fact 0.3: The narrator is a police officer during a period of intense anti-European sentiment.
  Fact 0.4: The narrator's intellectual sympathies lie with the Burmese.
  Fact 0.5: The narrator's official role makes him a symbol of the oppressive imperial power.
  Fact 0.6: The narrator is subjected to constant baiting and jeering by the local people.
  Fact 0.7: The narrator is subjected to this baiting because of his role as a symbol of imperial power.
Sentence 1: The essay describes the experience of the English narrator , possibly Orwell himself , called upon to shoot an aggressive elephant while working as a police officer in Burma . Because the locals expect him to do the job , he does so against his better judgment , his anguish increased by the elephant 's slow and painful death . The story is regarded as a metaphor for British imperialism , and for Orwell 's view that `` when the white man turns tyrant it is his own freedom that he destroys . ''
  Fact 1.0: The essay describes the experience of the English narrator.
  Fact 1.1: The narrator is possibly Orwell himself.
  Fact 1.2: The narrator is called upon to shoot an aggressive elephant.
  Fact 1.3: The narrator is working as a police officer in Burma when he is called upon to shoot the elephant.
  Fact 1.4: The locals expect the narrator to shoot the elephant.
  Fact 1.5: The narrator shoots the elephant against his better judgment.
  Fact 1.6: The narrator's anguish is increased by the elephant's slow and painful death.
  Fact 1.7: The story is regarded as a metaphor for British imperialism.
  Fact 1.8: The story is regarded as a metaphor for Orwell's view that when the white man turns tyrant it is his own freedom that he destroys.

Retrieved items:
<item 1>
Shooting an Elephant
Retrieved 2011 - 10 - 08 . Jump up ^ `` Orwell still matters : Shooting an Elephant '' . rogalinski.com.pl -- Journalist blog . July 22 , 2011 . Archived from
the original on May 19 , 2012 . Retrieved 2011 - 10 - 02 . ^ Jump up to : `` Staloysius : Shooting an Elephant analysis '' . Archived from the original on 2012
- 04 - 06 . Retrieved 2011 - 10 - 08 . Jump up ^ `` Oppapers : Shooting an Elephant analysis '' . Retrieved 2011 - 10 - 10 . Jump up ^ `` Shooting an Elephant
'' . IMDb . September 9 , 2014 . Retrieved February 21 , 2015 . Further reading ( edit ) Shooting an Elephant `` Audio Version of Shooting an Elephant '' Audio
version of `` Shooting an Elephant '' read by Patrick E. McLean Orwell , George ( 1968 ) ( 1958 ) . Selected Writings . Heinemann Educational Books .
</item 1>

<item 2>
The Green Mile (novel)
Even at the end , during his execution , he asks Paul Edgecombe not to put on the traditional black silk mask used to block the view of the prisoner 's face
because he fears the dark . Coffey is described as `` knowing his own name and not much else '' and lacks the capability to do so much as tie a simple knot .
However , he is convicted of luring the girls away from their home , disposing of the watchdog , carefully planning and using abilities he would otherwise not
be expected to have . He is the calmest and mildest prisoner the guards have ever seen , despite his hulking form . He turns out to be innocent of what he is
accused of , but chooses to die anyway . Percy Wetmore -- He is a young and sadistic guard . He is disliked by Paul and the other guards because of his ways ,
but they can not do anything about it because he is the nephew of the governor 's wife . He is very homophobic and attacks Eduard Delacroix for allegedly
touching him , although it was an accident caused by Del stumbling out of the prison truck .
</item 2>

<item 3>
Shooting an Elephant
After Orwell 's death in 1950 , the essay was republished several times , including in Shooting an Elephant and Other Essays ( 1950 ) , Inside the Whale and
Other Essays ( 1957 ) , and Selected Writings ( 1958 ) . Contents ( hide ) 1 Context 2 Events 3 Themes 3.1 Imperialism 3.2 Conqueror and conquered 3.3
Conscience 4 Film adaptation 5 Fact or fiction 6 See also 7 References 8 Further reading Context ( edit ) Britain conquered Burma over a period of 62 years (
1823 -- 1886 ) , during which three Anglo - Burmese wars took place , and incorporated it into its Indian Empire . It was administered as a province of India
until 1937 , when it became a separate , self - governing colony , attaining its independence on January 4 , 1948 . With a strong interest in the lives of the
working class , Orwell -- born in India to a middle - class family , but brought up in Britain -- held the post of assistant superintendent in the British
Indian Imperial Police in Burma from 1922 to 1927 .
</item 3>

<item 4>
Shooting an Elephant
Fact or fiction ( edit ) The degree to which the story is fiction has been disputed . In his biography of Orwell , George Orwell : A Life , Bernard Crick cast
doubt on the idea that Orwell himself actually shot an elephant . No independent account of Orwell 's actions has been found and there was no official record of
the incident , which was unusual considering the destruction of valuable property . Peter Davison , the editor of Orwell 's Complete Works , includes an
interview with George Stuart , a contemporary of Orwell in Burma , who said that Orwell was transferred to Kathar as punishment for shooting an elephant . `` An
elephant was considered a valuable asset to any timber firm ... and Orwell would have been severely reprimanded for such unnecessary slaughter . It was not long
after the incident that he was transferred from Moulmein to a quiet post in Upper Burma called Katha . '' Davison also includes in the complete works a news
item from the Rangoon Gazette , March 22 , 1926 which describes a Major E.C. Kenny shooting an elephant in similar circumstances .
</item 4>

<item 5>
Shooting an Elephant
After inquiring as to the elephant 's behavior and delaying for some time , he shoots the elephant several times , wounding it but unable to kill it . The
narrator then leaves the beast , unable to be in its presence as it continues to suffer . He later learns that it was stripped , nearly to the bone , within
hours . His elderly colleagues agree that killing the elephant was the best thing to do , but the younger ones believe that it was worth more than the Indian it
killed . The narrator then wonders if they will ever understand that he did it `` solely to avoid looking a fool . '' Themes ( edit ) Imperialism ( edit ) An
anti-imperialist writer , Orwell promotes the idea that , through imperialism , both conqueror and conquered are destroyed . Orwell clearly states his
displeasure with colonial Britain : `` I had already made up my mind that imperialism was an evil thing ... I was all for the Burmese and all against their
oppressors , the British . '' The narrator perceives that the conqueror is not in control , but it is rather the will of the people that governs his actions .
</item 5>

<item 6>
Shooting an Elephant
Shooting an elephant - wikipedia Shooting an elephant Jump to : navigation , search `` Shooting an Elephant '' Cover of first anthology publication Author
George Orwell Country United Kingdom Genre ( s ) Unknown whether fiction or non-fiction Published in New Writing Publication date 1936 `` Shooting an Elephant
'' is an essay by George Orwell , first published in the literary magazine New Writing in late 1936 and broadcast by the BBC Home Service on 12 October 1948 .
The essay describes the experience of the English narrator , possibly Orwell himself , called upon to shoot an aggressive elephant while working as a police
officer in Burma . Because the locals expect him to do the job , he does so against his better judgment , his anguish increased by the elephant 's slow and
painful death . The story is regarded as a metaphor for British imperialism , and for Orwell 's view that `` when the white man turns tyrant it is his own
freedom that he destroys . '' Orwell spent some of his life in Burma in a position akin to that of the narrator , but the degree to which his account is
autobiographical is disputed , with no conclusive evidence to prove it to be fact or fiction .
</item 6>

<item 7>
Ramcharitmanas
The Truth of Babri Mosque . iUniverse . ISBN 978 - 1 - 4759 - 4289 - 7 . Pillai , Poornima ; Bharti , Jyotsna ( 2005 ) . Gateway to Indian Classical Literature
. Asiapac Books Pte Ltd . ISBN 978 - 981 - 229 - 427 - 2 . Pinch , William R. ( 17 March 2006 ) . Warrior Ascetics and Indian Empires . Cambridge University
Press . ISBN 978 - 0 - 521 - 85168 - 8 . Puri , B.N. ; Das , M.N. ( 1 December 2003 ) . A Comprehensive History of India : Comprehensive history of medieval
India . Sterling Publishers Pvt. Ltd . ISBN 978 - 81 - 207 - 2508 - 9 . Quinn , Edward ( 1 January 2009 ) . Critical Companion to George Orwell . Infobase
Publishing . ISBN 978 - 1 - 4381 - 0873 - 5 .
</item 7>

<item 8>
Shooting an Elephant
`` Moulmein used to be full of elephants ... '' ( employed to ) haul logs in the timber firms . `` Ordinary tamed elephants have been part of Burmese life for
centuries , ... the rare and revered white elephant , is believed in Buddhist legend to be a symbol of purity and power . '' By the time Orwell moved to
Moulmein , in 1926 , `` ... he was most probably ambivalent about the colonial state of which he was a part . The Kipling - inspired romance of the Raj had been
worn thin by the daily realities of his job in which , ... he witnessed ' the dirty work of Empire at close quarters ' . '' Orwell writes how he was trapped
between his own resentment towards the Empire and the Burmese people 's resentment towards him . As a member of the ruling power , he is cornered into doing
what the `` natives '' expect of him : `` He wears a mask , and his face grows to fit it . '' `` Events ( edit ) A passport photo of Orwell , taken during his
time in the Burmese police force .
</item 8>

<item 9>
Shooting an Elephant
Although it is not the narrator 's wish to shoot the elephant , and even though he holds a weapon far beyond the technological capabilities of the natives , his
will is not his own and , due to their expectation , he realises that he must shoot the elephant ; `` I was only an absurd puppet pushed to and fro by the will
of those yellow faces behind . '' Reflectively , the narrator realises that being forced to impose strict laws and to shoot the elephant -- he states his
feelings against the act , but submits after comprehending he `` had got to shoot the elephant '' -- illustrates an inherent problem of hegemony : `` when the
white man turns tyrant it is his own freedom that he destroys . '' By enforcing the strict British rule , he is forfeiting his freedom while concurrently
oppressing the Burmese . Conqueror and conquered ( edit ) The narrator 's situation throughout the essay is one of little prospect or prominence . He comments
on how , even though he is of the ruling class , he finds himself either largely ignored by the Burmese people or hated .
</item 9>

<item 10>
Shooting an Elephant
Selected Writings . Heinemann Educational Books . ISBN 0 - 435 - 13675 - 5 . Orwell , George ( 1969 ) ( 1957 ) . Inside the Whale and other essays . ISBN 0 - 14
- 001185 - 4 . ( hide ) George Orwell Bibliography Novels Burmese Days ( 1934 ) A Clergyman 's Daughter ( 1935 ) Keep the Aspidistra Flying ( 1936 ) Coming Up
for Air ( 1939 ) Animal Farm ( 1945 ) Nineteen Eighty - Four ( 1949 ) Nonfiction Down and Out in Paris and London ( 1933 ) The Road to Wigan Pier ( 1937 )
Homage to Catalonia ( 1938 ) Essays `` A Hanging '' ( 1931 ) `` The Spike '' ( 1931 ) `` Bookshop Memories '' ( 1936 ) `` Shooting an Elephant '' ( 1936 ) ``
Spilling the Spanish Beans '' ( 1937 ) `` Boys ' Weeklies '' ( 1940 ) `` Inside the Whale '' ( 1940 ) `` My Country Right or Left '' (
</item 10>

<item 11>
Shooting an Elephant
) `` Inside the Whale '' ( 1940 ) `` My Country Right or Left '' ( 1940 ) `` England Your England '' ( 1941 ) `` The Lion and the Unicorn : Socialism and the
English Genius '' ( 1941 ) `` The Art of Donald McGill '' ( 1940 ) `` Poetry and the Microphone '' ( 1943 ) `` Raffles and Miss Blandish '' ( 1944 ) `` Good Bad
Books '' ( 1945 ) `` Notes on Nationalism '' ( 1945 ) `` Books v. Cigarettes '' ( 1946 ) `` Confessions of a Book Reviewer '' ( 1946 ) `` Decline of the English
Murder '' ( 1946 ) `` A Good Word for the Vicar of Bray '' ( 1946 ) `` How the Poor Die '' ( 1946 ) `` The Moon Under Water '' ( 1946 ) `` A Nice Cup of Tea ''
( 1946 ) `` Pleasure Spots '' ( 1946 ) `` Politics and the English Language '' ( 1946 ) `` The Politics of Starvation '' ( 1946 ) `` Politics vs.
</item 11>

<item 12>
Shooting an Elephant
wikipedia.org/w/index.php?title=Shooting_an_Elephant&oldid=825385267 '' Categories : Essays by George Orwell 1936 essays Works originally published in British
magazines Works originally published in literary magazines Hidden categories : Pages using deprecated image syntax Talk Contents About Wikipedia Dansk Deutsch
Español Esperanto עברית Svenska 中文 Edit links This page was last edited on 13 February 2018 , at 02 : 41 . About Wikipedia
</item 12>

<item 13>
Shooting an Elephant
As ruler , he notes that it is his duty to appear resolute , with his word being final . I perceived in this moment that when the white man turns tyrant it is
his own freedom that he destroys . He becomes a sort of hollow , posing dummy , the conventionalized figure of a sahib . For it is the condition of his rule
that he shall spend his life in trying to impress the `` natives , '' and so in every crisis he has got to do what the `` natives '' expect of him . He wears a
mask , and his face grows to fit it . I had got to shoot the elephant . I had committed myself to doing it when I sent for the rifle . A sahib has got to act
like a sahib ; he has got to appear resolute , to know his own mind and do definite things . To come all that way , rifle in hand , with two thousand people
marching at my heels , and then to trail feebly away , having done nothing -- no , that was impossible . The crowd would laugh at me . And my whole life , every
white man 's life in the East , was one long struggle not to be laughed at .
</item 13>

<item 14>
The Green Mile (novel)
Despite believing himself to be an `` Enlightenment '' man , he displays prejudice in his stance on `` Negroes '' and tries to convince Paul of John Coffey 's
guilt . Elaine Connelly -- A friend of Paul in the present - day nursing home where he tells his story . She is later revealed to be the grandmother of the
Speaker of the Georgia House of Representatives , using this position to scare Brad Dolan from harassing Paul . Homer Cribus -- The Sheriff of Trapingus County
, where the murders of the Detterick twins took place . Despite playing no part in apprehending John Coffey , he later shows up at the execution . An outspoken
Baptist with strong racial prejudice and immensely overweight , he later succumbs to a heart attack while having sex with a 17 - year - old African American in
his office . Rob McGee -- The Deputy Sheriff of Trapingus County , who led the search party which found John Coffey . While displaying strong doubt about Coffey
's guilt after being shown signs of innocence by Paul Edgecombe , he is still powerless to call for an appeal as he is subordinate to Sheriff Cribus , whom he
allegedly hopes to succeed .
</item 14>

<item 15>
Shooting an Elephant
He remarks in the first sentence , `` I was hated by large numbers of people -- the only time in my life that I have been important enough for this to happen to
me . '' Only with the expectation of a killing do the locals find him `` momentarily worth watching . '' He describes how , as a police officer , he was often a
target for mockery from the locals , as was any European who provided an easy target . In contrast to his description of the natives as `` little beasts '' ,
the narrator labels the elephant as a `` great beast '' , suggesting he holds it in higher esteem than the locals . This is somewhat paradoxical , however , as
the narrator 's own job is demeaning and forces him to see `` the dirty work of the Empire at close quarters '' . The narrator singles out `` Buddhist priests
'' -- persons synonymous with peace and goodwill -- to be `` the worst of all '' and comments on how he would gladly `` drive a bayonet into a Buddhist priest
's guts '' . Having killed the elephant , the narrator considers how he was glad it killed the `` coolie '' as that gave him full legal backing .
</item 15>

<item 16>
Shooting an Elephant
In Moulmein , the narrator -- Orwell , writing in the first person -- is a police officer during a period of intense anti-European sentiment . Although his
intellectual sympathies lie with the Burmese , his official role makes him a symbol of the oppressive imperial power . As such , he is subjected to constant
baiting and jeering by the local people . After receiving a call regarding a normally tame elephant 's rampage , the narrator , armed with a . 44 caliber
Winchester rifle and riding on a pony , goes to the town where the elephant has been seen . Entering one of the poorest quarters , he receives conflicting
reports and contemplates leaving , thinking the incident is a hoax . The narrator then sees a village woman chasing away children who are looking at the corpse
of an Indian whom the elephant has trampled and killed . He sends an order to bring an elephant rifle and , followed by a group of roughly a few thousand people
, heads toward the paddy field where the elephant has rested in its tracks . Although he does not want to kill the elephant now that it seems peaceful , the
narrator feels pressured by the demand of the crowd for the act to be carried out .
</item 16>

<item 17>
Shooting an Elephant
Literature : An Examination of Gulliver 's Travels '' ( 1946 ) `` The Prevention of Literature '' ( 1946 ) `` Riding Down from Bangor '' ( 1946 ) `` Second
Thoughts on James Burnham '' ( 1946 ) `` Some Thoughts on the Common Toad '' ( 1946 ) `` Why I Write '' ( 1946 ) `` Lear , Tolstoy and the Fool '' ( 1947 ) ``
The English People '' ( 1947 ) `` Such , Such Were the Joys '' ( 1952 ) Collections `` As I Please '' ( 1943 -- 1947 ) `` London Letters '' ( 1941 -- 1946 )
Betrayal of the Left ( 1941 ) Inside the Whale and Other Essays ( 1940 ) Critical Essays ( 1946 ) Related Searchlight Books Secker and Warburg Victor Gollancz
Ltd Eileen O'Shaughnessy Sonia Orwell Orwell 's list ( 1949 ) Eric & Us Why Orwell Matters Orwell Award Orwell Prize Orwellian Retrieved from ``
https://en.wikipedia.org/w/index.
</item 17>

<item 18>
Ramcharitmanas
Sumitra Kaikeyi Shanta Rama Bharata Lakshmana Shatrughna Sita Urmila Mandavi Shrutakirti Lava Kusha ( genealogy ) Vanara Hanuman Sugriva Vali Tara Rumā Angada
Nala Nila Kesari Anjana Makardhwaja Rakshasa Ravana Vibhishana Kumbhakarna Indrajit Akshayakumara Atikaya Kabandha Khara Dushan Mandodari Maricha Mayasura
Narantaka - Devantaka Prahasta Sarama Subahu Sulochana Sumali Surpanakha Tataka Trijata Trishira Viradha Sages Agastya Ahalya Arundhati Bharadwaja Kambhoja
Parashurama Vasistha Vishvamitra Rishyasringa Other characters and concepts Lakshmana rekha Jambavan Janaka Kushadhwaja Jatayu Manthara Ashwapati Maya Sita
Sampati Shabari Shravan Vedavati Places Ayodhya Mithila Dandakaranya Kishkindha Lanka Seven Books ( Kandas ) Bala Ayodhya Aranya
</item 18>

<item 19>
Shooting an Elephant
Kenny shooting an elephant in similar circumstances . When one biographer questioned Orwell 's wife , Sonia Brownell , she replied , `` Of course he shot a
fucking a ( sic ) elephant . He said he did . Why do you always doubt his word ! '' See also ( edit ) Burmese Days Chunee George Orwell bibliography Musth Such
, Such Were the Joys References ( edit ) ^ Jump up to : Runciman , David . Political Hypocrisy : The Mask of Power , from Hobbes to Orwell and Beyond .
Princeton University Press , 2010 , pp. 182 -- 183 . ^ Jump up to : Orwell , George . `` Shooting an Elephant '' , The Literature Network , accessed April 17 ,
2011 . Jump up ^ George Orwell : A Life ^ Jump up to : Larkin , Emma ( 2005 ) . Finding George Orwell in Burma ( First American ed . ) . New York : The Penguin
Press . ISBN 1 - 59420 - 052 - 1 . Jump up ^ `` Elements of Fiction and Total Effect in Shooting an Elephant by George Orwell ( 2004 ) '' .
</item 19>

<item 20>
Shooting an Elephant
The essay finishes with him wondering if they will even understand his motive for having killed the elephant as he merely wished to salvage his pride .
Conscience ( edit ) The narrator 's conscience plagues him greatly as he finds himself trapped between the `` hatred of the empire ( he ) served '' and his ``
rage against the evil - spirited little beasts who tried to make ( his ) job impossible . '' He claims that he is `` all for the Burmese and all against the
British '' and goes on to say that `` feelings like these are the normal by - products of imperialism ; ask any Anglo - Indian official , if you can catch him
off duty . '' This creates a sense of empathy from the imperialists for the natives , but as they treat their conquerors badly , they start to feel less guilty
and so treat them badly once more . Film adaptation ( edit ) In 2015 , `` Shooting an Elephant '' was adapted into a short film by director Juan Pablo Rothie
and Academy Award nominated writer Alec Sokolow . The film was shot entirely on location in Nepal starring Barry Sloane as Eric Blair . Fact or fiction ( edit )
The degree to which the story is fiction has been disputed .
</item 20>
=== END ITEM id=93da45423576cb5f ===
