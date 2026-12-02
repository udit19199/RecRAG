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

This file has 5 items.

=== ITEM id=c9ea3721ce5124ab ===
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
The digestive system includes the gastrointestinal tract (about 9 metres from mouth to anus) and accessory organs: liver, gallbladder, and pancreas. The mouth,
salivary glands, tongue, teeth, and epiglottis also aid digestion. Most digestion occurs in the small intestine; the colon absorbs water and stores waste. The
stomach’s gastric glands secrete substances essential to its function. Colon muscles and electrical rhythms drive peristalsis and form haustra. The c
</item 1>

<item 2>
Small intestine
This occurs because the lipase is water - soluble but the fatty triglycerides are hydrophobic and tend to orient towards each other and away from the watery
intestinal surroundings . The bile salts emulsify the triglycerides in the watery surroundings until the lipase can break them into the smaller components that
are able to enter the villi for absorption . Some carbohydrates are degraded into simple sugars , or monosaccharides ( e.g. , glucose ) . Pancreatic amylase
breaks down some carbohydrates ( notably starch ) into oligosaccharides . Other carbohydrates pass undigested into the large intestine and further handling by
intestinal bacteria . Brush border enzymes take over from there . The most important brush border enzymes are dextrinase and glucoamylase , which further break
down oligosaccharides . Other brush border enzymes are maltase , sucrase and lactase . Lactase is absent in some adult humans and , for them , lactose , like
most poly - saccharides , is not digested in the small intestine . Some carbohydrates , such as cellulose , are not digested at all , despite being made of
multiple glucose units .
</item 2>

<item 3>
Mucus lubricates the intestine, while small, digested food particles are absorbed through its wall into blood. Chyme enters the duodenal bulb, then passes
through the C-shaped duodenum, where most digestion occurs. Segmentation mixes and slowly moves chyme, allowing absorption. The jejunum’s circular folds and
villi increase surface area for nutrient uptake. The ileum absorbs vitamin B12, bile acids, and remaining nutrients; chyle travels through the lymphatic system.
Remaining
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
Human digestive system
The large intestine includes the rectum and anal canal . Small intestine ( edit ) Lower GI tract - 3 ) Small intestine ; 5 ) Cecum ; 6 ) Large intestine
Duodenum Food starts to arrive in the small intestine one hour after it is eaten , and after two hours the stomach has emptied . Until this time the food is
termed a bolus . It then becomes the partially digested semi-liquid termed chyme . In the small intestine , the pH becomes crucial ; it needs to be finely
balanced in order to activate digestive enzymes . The chyme is very acidic , with a low pH , having been released from the stomach and needs to be made much
more alkaline . This is achieved in the duodenum by the addition of bile from the gall bladder combined with the bicarbonate secretions from the pancreatic duct
and also from secretions of bicarbonate - rich mucus from duodenal glands known as Brunner 's glands . The chyme arrives in the intestines having been released
from the stomach through the opening of the pyloric sphincter . The resulting alkaline fluid mix neutralises the gastric acid which would damage the lining of
the intestine .
</item 5>

<item 6>
Sensory cues stimulate saliva secretion, which moistens and softens food, helps chewing form a smooth bolus, and lubricates swallowing into the esophagus.
Salivary amylase begins starch digestion into simpler sugars, accounting for about 30% of initial starch breakdown. Salivary lipase starts fat digestion and is
especially important in infants before pancreatic lipase is fully developed.
</item 6>

<item 7>
Most digestion occurs in the small intestine. Acidic chyme enters the duodenum through the pyloric sphincter, where bile and bicarbonate-rich pancreatic and
Brunner’s gland secretions neutralize it and create conditions for digestive enzymes. The cecum receives material from the ileum; the ileocecal valve slows its
passage into the colon. The large intestine reabsorbs water and minerals and hosts gut-flora fermentation. Waste becomes feces, moves by peristalsis
</item 7>

<item 8>
The stomach produces chyme, which passes through the pylorus into the duodenum for further digestion. About 95% of nutrient absorption occurs in the small
intestine; the colon reabsorbs water and minerals and absorbs some bacteria-produced vitamins. Vitamin B12 is protected in the stomach by haptocorrin, then
binds intrinsic factor and is absorbed in the ileum. The stomach can hold about one litre in adults. The spleen breaks down old blood cells; resulting bilirub
</item 8>

<item 9>
Small intestine
This is because the cellulose is made out of beta - glucose , making the inter-monosaccharidal bindings different from the ones present in starch , which
consists of alpha - glucose . Humans lack the enzyme for splitting the beta - glucose - bonds , something reserved for herbivores and bacteria from the large
intestine . Absorption ( edit ) Digested food is now able to pass into the blood vessels in the wall of the intestine through either diffusion or active
transport . The small intestine is the site where most of the nutrients from ingested food are absorbed . The inner wall , or mucosa , of the small intestine is
lined with simple columnar epithelial tissue . Structurally , the mucosa is covered in wrinkles or folds called plicae circulares , which are considered
permanent features in the wall of the organ . They are distinct from rugae which are considered non-permanent or temporary allowing for distention and
contraction . From the plicae circulares project microscopic finger - like pieces of tissue called villi ( Latin for `` shaggy hair '' ) . The individual
epithelial cells also have finger - like projections known as microvilli .
</item 9>

<item 10>
Human digestive system
Chyle is then transported through the lymphatic system to the rest of the body . The suspensory muscle marks the end of the duodenum and the division between
the upper gastrointestinal tract and the lower GI tract . The digestive tract continues as the jejunum which continues as the ileum . The jejunum , the
midsection of the small intestine contains circular folds , flaps of doubled mucosal membrane which partially encircle and sometimes completely encircle the
lumen of the intestine . These folds together with villi serve to increase the surface area of the jejunum enabling an increased absorption of digested sugars ,
amino acids and fatty acids into the bloodstream . The circular folds also slow the passage of food giving more time for nutrients to be absorbed . The last
part of the small intestine is the ileum . This also contains villi and vitamin B12 ; bile acids and any residue nutrients are absorbed here . When the chyme is
exhausted of its nutrients the remaining waste material changes into the semi-solids called feces , which pass to the large intestine , where bacteria in the
gut flora further break down residual proteins and starches .
</item 10>

<item 11>
Human digestive system
The mucus component lubricates the walls of the intestine . When the digested food particles are reduced enough in size and composition , they can be absorbed
by the intestinal wall and carried to the bloodstream . The first receptacle for this chyme is the duodenal bulb . From here it passes into the first of the
three sections of the small intestine , the duodenum . ( The next section is the jejunum and the third is the ileum ) . The duodenum is the first and shortest
section of the small intestine . It is a hollow , jointed C - shaped tube connecting the stomach to the jejunum . It starts at the duodenal bulb and ends at the
suspensory muscle of duodenum . The attachment of the suspensory muscle to the diaphragm is thought to help the passage of food by making a wider angle at its
attachment . Most food digestion takes place in the small intestine . Segmentation contractions act to mix and move the chyme more slowly in the small intestine
allowing more time for absorption ( and these continue in the large intestine ) .
</item 11>

<item 12>
Small intestine
The three major classes of nutrients that undergo digestion are proteins , lipids ( fats ) and carbohydrates : Proteins are degraded into small peptides and
amino acids before absorption . Chemical breakdown begins in the stomach and continues in the small intestine . Proteolytic enzymes , including trypsin and
chymotrypsin , are secreted by the pancreas and cleave proteins into smaller peptides . Carboxypeptidase , which is a pancreatic brush border enzyme , splits
one amino acid at a time . Aminopeptidase and dipeptidase free the end amino acid products . Lipids ( fats ) are degraded into fatty acids and glycerol .
Pancreatic lipase breaks down triglycerides into free fatty acids and monoglycerides . Pancreatic lipase works with the help of the salts from the bile secreted
by the liver and stored in the gall bladder . Bile salts attach to triglycerides to help emulsify them , which aids access by pancreatic lipase .
</item 12>

<item 13>
The digestive tract contains specialized cells, including gastric gland cells, taste cells, pancreatic duct cells, enterocytes, and microfold cells; some
organs, such as the large intestine, also contribute to excretion. The mouth begins digestion using salivary glands, teeth, and the tongue. It comprises the
vestibule (between teeth, lips, and cheeks) and the oral cavity proper. Most of it is lined by mucus-producing oral mucosa, which lubricates the surfaces and
continues as thin
</item 13>

<item 14>
The small intestine, between the stomach and large intestine, is the main site of nutrient and mineral absorption. Its three regions are the duodenum, jejunum,
and ileum. The duodenum begins digestion and receives bile and pancreatic juice through the pancreatic duct, regulated by the sphincter of Oddi. Villi increase
absorptive surface area. The ileum contains Peyer’s patches; the duodenum has Brunner’s glands. It develops from the embryonic midg
</item 14>

<item 15>
The human digestive system comprises the gastrointestinal tract and accessory organs: tongue, salivary glands, pancreas, liver, and gallbladder. Digestion
begins in the mouth, where chewing mixes food with saliva to form a swallowable bolus. Food travels through the esophagus and stomach, then is broken into
smaller components for absorption and assimilation. The tract includes the pharynx, esophagus, stomach, small intestine, colon, rectum, and anus. Imaging may
examine
</item 15>

<item 16>
Humans cannot digest cellulose because its β-glucose bonds differ from starch’s α-glucose bonds; digestion requires enzymes found in herbivores or some
large-intestine bacteria. The small intestine absorbs most nutrients into blood vessels by diffusion or active transport. Its simple columnar mucosa has
permanent folds (plicae circulares), covered with villi, whose epithelial cells bear microvilli. Rugae, unlike plicae, are temporary folds that allow distention
and contraction.
</item 16>

<item 17>
Digestion begins in the mouth: teeth grind food, while the tongue and saliva form a swallowable bolus. Salivary amylase and lingual lipase start digestion;
saliva also cleans the mouth, provides antibodies, and carries vitamin B safely through stomach acid. The epiglottis protects the airway during swallowing.
Peristalsis moves food through the esophagus and gut; stomach gastric juice and mucus produce chyme. Most digestion occurs in the small intestine,
</item 17>

<item 18>
By week 10, the small-intestinal loop returns to the abdomen after rotating anticlockwise between weeks 6 and 10, then rotates another 180 degrees, helping form
the large intestine’s twisted shape. The pyloric sphincter controls food passage into the duodenum. Most chemical digestion occurs in the small intestine, where
pancreatic enzymes and gallbladder bile enter in response to cholecystokinin. Secretin prompts the pancreas to release bicarbonate, neutralizing stomach acid
</item 18>

<item 19>
Small intestine
By week 10 , the loop retracts back into the abdomen . Between weeks six and ten the small intestine rotates anticlockwise , as viewed from the front of the
embryo . It rotates a further 180 degrees after it has moved back into the abdomen . This process creates the twisted shape of the large intestine . Function (
edit ) Food from the stomach is allowed into the duodenum through the pylorus by a muscle called the pyloric sphincter . Digestion ( edit ) The small intestine
is where most chemical digestion takes place . Many of the digestive enzymes that act in the small intestine are secreted by the pancreas and liver and enter
the small intestine via the pancreatic duct . Pancreatic enzymes and bile from the gallbladder enter the small intestine in response to the hormone
cholecystokinin , which is produced in the small intestine in response to the presence of nutrients . Secretin , another hormone produced in the small intestine
, causes additional effects on the pancreas , where it promotes the release of bicarbonate into the duodenum in order to neutralize the potentially harmful acid
coming from the stomach .
</item 19>

<item 20>
Human digestive system
This breaks down fats to some degree though is not as efficient as the pancreatic lipase . The pylorus , the lowest section of the stomach which attaches to the
duodenum via the pyloric canal , contains countless glands which secrete digestive enzymes including gastrin . After an hour or two , a thick semi-liquid called
chyme is produced . When the pyloric sphincter , or valve opens , chyme enters the duodenum where it mixes further with digestive enzymes from the pancreas ,
and then passes through the small intestine , where digestion continues . When the chyme is fully digested , it is absorbed into the blood . 95 % of absorption
of nutrients occurs in the small intestine . Water and minerals are reabsorbed back into the blood in the colon of the large intestine , where the environment
is slightly acidic . Some vitamins , such as biotin and vitamin K produced by bacteria in the gut flora of the colon are also absorbed . The parietal cells in
the fundus of the stomach , produce a glycoprotein called intrinsic factor which is essential for the absorption of vitamin B12 .
</item 20>
=== END ITEM id=c9ea3721ce5124ab ===

=== ITEM id=13d3127d2e703261 ===
Gold sentences and facts:
Sentence 0: Essence is a monthly magazine for African American women between the ages of 18 and 49.
  Fact 0.0: Essence is a monthly magazine.
  Fact 0.1: Essence is for African American women.
  Fact 0.2: Essence is aimed at women between the ages of 18 and 49.
Sentence 1: ALT for Damerne (meaning "All for the Ladies" in English) is a Danish language weekly women's magazine published in Copenhagen, Denmark.
  Fact 1.0: ALT for Damerne is a women's magazine.
  Fact 1.1: ALT for Damerne means 'All for the Ladies' in English.
  Fact 1.2: ALT for Damerne is written in the Danish language.
  Fact 1.3: ALT for Damerne is a weekly magazine.
  Fact 1.4: ALT for Damerne is published in Copenhagen, Denmark.

Retrieved items:
<item 1>
The entries cover magazines, journalists, writers, and the meaning of “review.” Children’s titles include bimonthly Jack and Jill and National Wildlife
Federation nature magazines Ranger Rick, Ranger Rick Jr., and Ranger Rick Cub. Women’s magazines include Macedonian Tea Moderna and Danish ALT for Damerne.
Other publications range from Adventist Review and conservative National Review to the Human Life Review, Henry James Review, and defunct American Mercury and
Insurgent49. Profiles include Rosie O’Donnell
</item 1>

<item 2>
Esquire (magazine)
Esquire is an American men's magazine, published by the Hearst Corporation in the United States.

 Founded in 1933, it flourished during the Great Depression under the guidance of founders Arnold Gingrich, David A. Smart and Henry L. Jackson.
</item 2>

<item 3>
Elle (magazine)
Elle is a worldwide lifestyle magazine of French origin that focuses on fashion, beauty, health, and entertainment.

 "Elle" is also the world's best-selling fashion magazine.

 It was founded by Pierre Lazareff and his wife Hélène Gordon in 1945.

 The title, in French, means "she" or "her".
</item 3>

<item 4>
Hänt Bild (Swedish weekly, 2003–, Aller); Hänt Extra (Swedish celebrity/youth weekly); Girlfriends (lesbian culture, 1993–2006); Rap-Up (hip-hop/R&B quarterly,
2001–); Sculptural Pursuit (quarterly art); DIVA (UK lesbian monthly, 1994–); Elle (global fashion/lifestyle, founded 1945); Girls’ Life (US teen, 1994–
</item 4>

<item 5>
The entries survey magazines, broadcasters, websites, and media demographics. Publications range from children’s nature titles and women’s magazines to
political, religious, literary, and LGBTQ+ outlets; profiles include Rosie O’Donnell. Radio and TV examples span US local stations, regional Spectrum News
channels, and international youth/children’s networks. Adult-video sites include xHamster, YouPorn, and XVideos. Advertisers’ “key demographic” often means
adults 18–49, though targets vary
</item 5>

<item 6>
The entries cover popular-science and technology publications, media organizations, and a computer maker. Austrian German-language Universum is financially
supported by the Austrian National Science Foundation; U.S. Popular Science, founded in 1872, is award-winning and internationally distributed. Popular science
explains science for general audiences across media. NASA-sponsored Astrobiology Magazine has reported on space missions and life-universe research since 2000.
Other titles include culture magazine PAPER, PCMag, Windows: The Official Magazine, independent
</item 6>

<item 7>
Diva (magazine)
DIVA is a leading lesbian magazine in the United Kingdom, published monthly.

 It was launched in March 1994 by Millivres Ltd, under the editorship of Frances Williams and is now published by Twin Media Group, which is owned by Silke
Bader and Linda Riley.

 Silke Bader is also the publisher of Curve magazine in the USA and LOTL in Australia, and Linda Riley runs the European Diversity Awards and is the former
publisher of g3 magazine in the UK.
</item 7>

<item 8>
The Fader
The Fader (stylized as The FADER) is a New York City-based music magazine launched in 1999 by Rob Stone and Jon Cohen, covering music, style and culture.

 It was the first print publication to be released on iTunes.
</item 8>

<item 9>
Golf Digest
Golf Digest is a monthly golf magazine published by Condé Nast Publications in the United States.

 It is a generalist golf publication covering recreational golf and men's and women's competitive golf.

 Condé Nast Publications also publishes the more specialized "Golf for Women", "Golf World" and "Golf World Business".

 The magazine started in 1950, and was sold to The New York Times Company in 1969.

 The Times company sold their magazine division to Condé Nast in 2001.

 The headquarters of "Golf Digest" is in Des Moines, Iowa.
</item 9>

<item 10>
Essence (magazine)
Essence is a monthly magazine for African American women between the ages of 18 and 49.

 It is the only magazine that focuses on reaching an audience of black women, revolves around the black woman experience, and has remained for a long period of
time.

 The magazine covers fashion, lifestyle and beauty, with an intimate girlfriend-to-girlfriend tone, and its slogan "Fierce, Fun, and Fabulous" suggests the
magazine's goal of empowering African-American women.

 The topics the magazine discusses range from celebrities, to fashion, to point-of-view pieces addressing current issues in the African-American community.

 A number of its readers engage closely and personally with the publication, and it claims to be the magazine "for and about Black women".
</item 10>

<item 11>
SexIs
SexIs Magazine is a quarterly print publication and daily webzine devoted to sex and sexual culture, founded in 2008 by Web Merchants, parent company of sex toy
e-tailer EdenFantasys.com.

 The first print issue debuted in November 2009, distributed nationwide as an insert in "BUST magazine".

 The website publishes articles, columns, video presentations and news items daily.
</item 11>

<item 12>
Hänt Extra
Hänt Extra is a Swedish language weekly celebrity and youth magazine published by Aller Media in Stockholm, Sweden.
</item 12>

<item 13>
Universum (magazine)
Universum is an Austrian popular science magazine published in German and based in Vienna, Austria.

 The magazine is the only Austrian publication in the field of popular science, because Germany-published magazines dominate the field in the country.

 The magazine is financially supported by the Austrian National Science Foundation.
</item 13>

<item 14>
Shape (magazine)
Shape is a monthly English language fitness magazine started by Weider Publications in 1981, founded by Christine MacIntyre (a pioneer in women's free weight
fitness) and became the number one women's fitness magazine.

 At that time, Weider Enterprises consisted primarily of the bodybuilding magazine "Muscle & Fitness".

 Joe Weider and Christine MacIntyre had differing views of how to present "Shape", Weider endorsing a less journalistic and more commercial approach to
articles, MacIntyre endorsing a more academic, doctor-based magazine.

 Weider also endorsed a sexier approach to editorial while MacIntyre endorsed a healthier look for women, eschewing sexiness in the models and the copy.

 MacIntyre largely won that battle, editing a magazine that required that every byline have an advanced medical degree, that cover models should look healthy
rather than sexy, and that sexist language be avoided.

 Christine MacIntyre was the editor-in-chief until her death in 1988.

 Tara Kraft is the current editor-in-chief.

 "Shape" found a readership based on that formula.
</item 14>

<item 15>
Girls' Life (magazine)
Girls' Life is an American teen magazine.

 It was launched in 1994 by Monarch Services.

 The magazine is headquartered in Baltimore, Maryland.
</item 15>

<item 16>
Essence Music Festival
The Essence Festival, known as "the party with a purpose", is an annual music festival which started in 1995 as a one-time event to celebrate the 25th
anniversary of "Essence", a magazine aimed primarily towards African-American women.

 It is the largest event celebrating African-American culture and music in the United States.

 Locally referred to as the Essence Fest, it has been held in New Orleans, Louisiana every year since 1994 except for 2006, when it was held in Houston, Texas
due to Hurricane Katrina's effect on New Orleans.

 It also held in Durban, KwaZulu-Natal in 2016.

 It features artists simultaneously performing on a main stage as well as four standing-room only superlounge stages.
</item 16>

<item 17>
Rap-Up
Rap-Up is a magazine launched in 2001 by founder Devin Lazerine.

 The publication was originally a website devoted to hip hop, until Lazerine decided to pitch the possibility of a magazine to several publishers.

 The magazine is focused on the hip hop and R&B aspect of the music industry, and predominantly features interviews with artists, actors and other entertainers.

 Issued quarterly, the magazine's target audience was the 14 to 28 demographic, although the demographic has become older over time.
</item 17>

<item 18>
Alt for Damerne
ALT for Damerne (meaning "All for the Ladies" in English) is a Danish language weekly women's magazine published in Copenhagen, Denmark.
</item 18>

<item 19>
Exclaim!
Exclaim!

 is a monthly Canadian music magazine that features in-depth coverage of new music across all genres with a special focus on Canadian and cutting-edge artists.

 Content is based on the monthly print publication, which publishes 9 issues per year, distributing over 103,000 copies to over 2,600 locations across Canada.

 The magazine has an average of 361,200 monthly readers.

 Their website, exclaim.ca, has an average of 675,000 unique visitors a month.
</item 19>

<item 20>
Hänt Bild
Hänt Bild is a celebrity magazine published in Sweden.

 The magazine was started in 2003.

 It is part of Aller Media AB.

 It is published on a weekly basis.
</item 20>
=== END ITEM id=13d3127d2e703261 ===

=== ITEM id=ad3fbe6ad9ff7419 ===
Gold sentences and facts:
Sentence 0: This article covers the professional life of George W. Bush , the 43rd President of the United States . Prior to his election as President in 2000 , Bush held numerous other positions , including being an oil executive , an owner of the Texas Rangers baseball team , and Governor of Texas . ( Also see Governorship of George W. Bush . )
  Fact 0.0: This article covers the professional life of George W. Bush.
  Fact 0.1: George W. Bush was the 43rd President of the United States.
  Fact 0.2: Bush was elected President in 2000.
  Fact 0.3: Before his election as President, Bush held numerous other positions.
  Fact 0.4: Bush was an oil executive.
  Fact 0.5: Bush was an owner of the Texas Rangers baseball team.
  Fact 0.6: Bush was Governor of Texas.
  Fact 0.7: The article Governorship of George W. Bush is a see-also reference.

Retrieved items:
<item 1>
Professional life of George W. Bush
Professional life of George W. Bush - wikipedia Professional life of George W. Bush Jump to : navigation , search George W. Bush This article covers the
professional life of George W. Bush , the 43rd President of the United States . Prior to his election as President in 2000 , Bush held numerous other positions
, including being an oil executive , an owner of the Texas Rangers baseball team , and Governor of Texas . ( Also see Governorship of George W. Bush . )
Contents ( hide ) 1 Business 1.1 Texas Rangers and allegations of insider trading 1.2 Early political career 2 See also 3 References Business ( edit ) Bush
began his industry career in 1979 , when he established Arbusto Energy , an oil and gas exploration company he financed with his education trust fund surplus
and money from other investors , including Dorothy Bush , Lewis Lehrman , William Henry Draper III , Bill Gammell , and James R. Bath , the last of whom
represented Salem bin Laden , a half - brother and cousin of Osama bin Laden .
</item 1>

<item 2>
Professional life of George W. Bush
Securities and Exchange Commission ( SEC ) ruled that it would not charge Bush with insider trading . On June 22 , Bush sold his 212,140 shares of stock anyway
for a net profit of $848,560 . The very next quarter , Harken announced losses of $23 million , which continued to the end of the year when the stock ``
plummeted from $4 to $1.25 '' . As President , Bush has refused to authorize the SEC to release its full report on the Harken investigation . When the Rangers
franchise was sold for $250 million in 1998 , at a total profit of $170 million , Bush personally received $14.9 million for his $600,000 investment . As
managing general partner of the Rangers , Bush assisted the team 's media relations and the construction of a new stadium . Many in Arlington protested that the
stadium was paid for with public funds , and when the stadium title was given to the Texas Rangers Organization , it effectively allowed Bush to cash out public
funds . His public role generated valuable goodwill and reinforced name recognition throughout Texas .
</item 2>

<item 3>
2005 World Series
Cup Chronicle - Telegraph Cup Book : World Series Category : World Series Chicago White Sox Based in Chicago , Illinois Franchise History Seasons Owners and
executives Managers Players Opening Day starting pitchers first - round draft picks Broadcasters Team records Award winners No - hitters Ballparks South Side
Park Comiskey Park Guaranteed Rate Field Spring training : * Recreation Park Palm Springs Stadium Plant Field Al Lopez Field Payne Park Ed Smith Stadium Tucson
Electric Park Camelback Ranch Culture and lore 1994 bat burglary 2008 Blackout Game Andy the Clown Armour Square / Bridgeport Black Sox Scandal Curse of the
Black Sox Eight Men Out Field of Dreams Shoeless Joe ( novel ) Captain Stubby and the Buccaneers Disco Demolition Night `` Do n't Stop Believin ' '' Gene Honda
The Hitless Wonders `` Let 's Go ,
</item 3>

<item 4>
Professional life of George W. Bush
Against the advice of his counsel , Bush repaid the loan by selling $848,000 worth of stock in Harken Energy . Harken reported significant financial losses
within a year of this sale , triggering allegations of insider trading . On March 27 , 1992 , the Securities and Exchange Commission concluded that Bush had a
`` preexisting plan '' to sell , that Bush had a `` relatively limited role in Harken management '' , and that it had not seen evidence of insider trading . The
subsequent SEC investigation ended in 1992 with a memo stating `` it appears that Bush did not engage in illegal insider trading , '' but noted that the memo ``
must in no way be construed as indicating that the party has been exonerated or that no action may ultimately result '' . Critics allege that this decision was
strongly influenced by the makeup of the SEC at the time , which heavily favored Bush . The chairman at the time was Richard Breeden , a good friend of the Bush
family 's who had been nominated to the SEC by President George H.W. Bush and who had been a lawyer in James Baker 's firm , Baker Botts .
</item 4>

<item 5>
Professional life of George W. Bush
In House of Bush , House of Saud , Craig Unger notes that at the time of Bush 's sale , Harken Energy `` was expected to run out of money in just three days ''
( p. 123 ) . In a last - ditch attempt to save the company , Harken was advised by the endowment fund of Harvard University to spin off two of its lower -
performing divisions . `` According to a Harken memo , if the plan did not go through , the company had ' no other source of immediate financing . ' '' Bush had
already taken out a $500,000 loan and sought Harken 's general counsel for advice . The reply was explicit : `` The act of trading , particularly if close in
time to the receipt of the inside information , is strong evidence that the insider 's investment decision was based on the inside information ... the insider
should be advised not to sell '' . This memo was turned over by Bush 's attorney the day after the U.S. Securities and Exchange Commission ( SEC ) ruled that it
would not charge Bush with insider trading .
</item 5>

<item 6>
Professional life of George W. Bush
Bush and who had been a lawyer in James Baker 's firm , Baker Botts . The SEC 's general counsel at the time was James Doty , who had been appointed by
President H.W. Bush and as a lawyer in James Baker 's firm , Baker Botts had represented George W. Bush when arrangements were made to acquire the Texas Rangers
baseball franchise ( although Doty recused himself from the investigation . ) . With Baker Botts representing W. Bush , the Saudi BinLaden family and W. Bush 's
funding conduit James R. Bath , Doty was involved in the frivilous litigation campaign launched in the attempt to intimidate BinLaden middleman James R Bath 's
business partner ( ( Charles W. ( `` Bill '' ) White ) ) into cooperating with the attempted cover - up of secret BinLaden Family funding of W. Bush 's
campaigns and businesses . Bush 's own lawyer was Robert Jordan , who had been `` partners with both Doty and Breeden at Baker Botts and who later became George
W. Bush 's ambassador to Saudi Arabia '' .
</item 6>

<item 7>
2005 World Series
2016 2017 2018 Houston Astros Formerly the Houston Colt . 45s Based in Houston , Texas Franchise Expansion Draft History Seasons Records No - hitters Awards
Players Managers Owners and executives First - round draft picks Opening Day starting pitchers All articles Ballparks Colt Stadium Houston Astrodome Minute Maid
Park Spring training : Geronimo Park Cocoa Expo Stadium Osceola County Stadium The Ballpark of the Palm Beaches Lore 1980 NL West tie - breaker game Killer B 's
2015 AL Wild Card Game Houston Strong Culture AstroTurf Orbit Crawford Boxes Tal 's Hill Continental League Houston Buffs Houston College Classic Ball Four (
Jim Bouton book ) The Bad News Bears in Breaking Training Murder at the World Series Night Game `` The Hot Tub '' ( Seinfeld episode ) Boyhood `` Holy Toledo !
'' Sunshine Kids Darryl Kile Award Key personnel Owner : Jim Crane President : Reid Ryan General Manager : Jeff Luhnow Manager : A.J.
</item 7>

<item 8>
Professional life of George W. Bush
Jump up ^ `` CNN.com - White House defends Bush handling of stock sale - July 3 , 2002 '' . Jump up ^ `` Files : Bush Knew Firm 's Plight Before Stock Sale '' .
Washington Post . 2002 - 07 - 21 . Retrieved 2007 - 01 - 02 . Jump up ^ http://www.austinchronicle.com/issues/vol17/issue19/pols.bush.html Jump up ^ `` Team
Player - Texas - Joe Nick Patoski '' . Jump up ^ `` ESPN.com - Major League Baseball - Friday : Bush gets to know Texas '' . Jump up ^ `` Bush Was n't Always a
Front - Runner '' . Washington Post . 1999 - 10 - 17 . Retrieved 2007 - 04 - 07 .
</item 8>

<item 9>
Houston Astros
In November 2010 , Drayton McLane announced that the Astros were being put up for sale . McLane stated that because the Astros were one of the few franchises in
Major League Baseball with only one family as the owners , he was planning his estate . McLane was 75 years old as of November 2011 . In March 2011 , local
Houston businessman Jim Crane emerged as the front - runner to purchase the franchise . In the 1980s , Crane founded an air freight business which later merged
with CEVA Logistics , and later founded Crane Capital Group . McLane and Crane had a previous handshake agreement for the franchise in 2008 , but Crane abruptly
changed his mind and broke off discussions . Crane also attempted to buy the Chicago Cubs in 2008 and the Texas Rangers during their 2010 bankruptcy auction .
Crane came under scrutiny because of previous allegations of discriminatory hiring practices regarding women and minorities , among other issues . This delayed
MLB 's approval process . During the summer of 2011 , a frustrated Crane hinted that the delays might threaten the deal .
</item 9>

<item 10>
Professional life of George W. Bush
In 1984 , Bush sold the company , hurt in the wake of the 1979 energy crisis , to Spectrum 7 , another Texas gas exploration firm . Under the terms of the sale
, Bush became CEO . Spectrum 7 lost revenue and was merged into Harken Energy Corporation in 1986 , with Bush becoming a director of Harken . Texas Rangers and
allegations of insider trading ( edit ) After working on his father 's successful 1988 presidential campaign , Bush learned from fellow Yale alumnus William
DeWitt , Jr. , that family friend Eddie Chiles wanted to sell the Texas Rangers baseball franchise along with the new sports stadium ; built on land acquired
under eminent domain law and built under funding financed through taxpayers ' funds backed by a bond issued for its debt . In April 1989 , Bush assembled a
group of investors from his father 's close friends , including fellow fraternity brother Roland W. Betts ; the group bought an 86 % share of the Rangers for
$75 million . Bush received a 2 % share by investing $606,302 , of which $500,000 was a bank loan .
</item 10>
=== END ITEM id=ad3fbe6ad9ff7419 ===

=== ITEM id=1af34e70ad9f942b ===
Gold sentences and facts:
Sentence 0:  Akrofuom is located in the Obuasi Municipal district of the Ashanti Region of Ghana.
  Fact 0.0: Akrofuom is located in the Obuasi Municipal district.
  Fact 0.1: The Obuasi Municipal district is in the Ashanti Region of Ghana.
Sentence 1: The Obuasi Municipality District is one of the twenty-seven (27) districts of the Ashanti Region of Ghana.
  Fact 1.0: The Obuasi Municipality District is one of the twenty-seven (27) districts of the Ashanti Region of Ghana.

Retrieved items:
<item 1>
Presbyterian University College
The Presbyterian University College, Ghana is a partially private & public university located at Abetifi-Kwahu in the Eastern Region of Ghana.

 It is one of the new universities in Ghana granted accreditation by the National Accreditation Board.

 It was established by the Presbyterian Church of Ghana on 23 November 2003 and inaugurated on 27 March 2004 by the president of Ghana, John Agyekum Kufuor.
</item 1>

<item 2>
Taifa, Accra
Taifa is a town in the Ga East Municipal District, a district in the Greater Accra Region of south-eastern Ghana near the capital Accra.

 Taifa is the twenty-sixth largest settlement in Ghana, in terms of population, with a population of 68,459 people.

 Taifa is located in the northwest suburbs area of Accra.

 It has a breakpoint on a railway line and a small park located on the northern edge of the location of the Taifa Ghana Atomic Energy Commission.

 At the Ghana 2000 census of 26 March 2000, the population was 26,145 inhabitants living in the city.

 Projections of 1 January 2007 estimated the population to be 48,927 inhabitants.

 In the census of 1984 there was only 1,009 inhabitants.

 The strong population growth of the Town is influenced by, among other things, a large number of illegal immigrants from west African countries who move to
towns and villages near the industrial town of Tema, just to find a job.
</item 2>

<item 3>
Abbalagere
Abbalagere was previously a Tobacco growing village, but now farmers are growing more Aracanut and plantation crops.

 Paddy, maize, vegetables are major crops.

 Most of farmers in the village are medium land holders.

 The village is close to Shimoga city, so many employees commute daily between the city and the village for work.
</item 3>

<item 4>
Tema
Tema is a city on the Bight of Benin and Atlantic coast of Ghana.

 It is located 25 km east of the capital city; Accra, in the region of Greater Accra, and is the capital of the Tema Metropolitan District.

 As of 2013, Tema is the eleventh most populous settlement in Ghana, with a population of approximately 161,612 people – a marked decrease from its 2005 figure
of 209,000.

 The Greenwich Meridian (00 Longitude) passes directly through the city.

 Tema is locally nicknamed the "Harbour Town" because of its status as Ghana's largest seaport.
</item 4>

<item 5>
Ewe people
The Ewe people (Ewe: "Eʋeawó" , lit.

 "Ewe people"; or " Eʋedukɔ́ ", lit.

 "Ewe nation","Eʋenyigba" Eweland;) are an African ethnic group.

 They are the largest ethnic group in Togo (32%), the third largest ethnic group in Ghana (14%), and are a minority ethnic group in southern Benin, Ivory Coast
and Nigeria.

 They speak the Ewe language (Ewe: "Eʋegbe" ) which belongs to the Niger-Congo family of languages.

 They are related to other speakers of Gbe languages, such as, the Fon, Gen, Phla Phera, and the Aja people of Togo and Benin.
</item 5>

<item 6>
Oku people (Sierra Leone)
The Oku people, also commonly known as Oku Mohammedans or "Aku Mohammedans"in Sierra Leone and as the "Aku Marabou" or "Oku Marabou" in the Gambia, are an
ethnic group in Sierra Leone and the Gambia.

 The Oku people are the descendants of liberated Africans of Yoruba descent from Southwest Nigeria who were liberated or came to Sierra Leone as settlers in the
mid 19th century and formed a distinctive ethnic group The Oku are virtually all Muslims and are known for their conservative muslim population.

 The British colonial government provided official recognition to the Oku Mohammedan community as a distinctive community in Sierra Leone.

 Although the Sierra Leone government officially considered the Oku people as members of the Creole ethnic group, many Sierra Leoneans consider the Oku people
as a distinctive ethnic group.
</item 6>

<item 7>
Techimantia
Techimantia is a city located in the Tano District of the Brong Ahafo Region of Ghana.

 It is one of the large cities in the region.

 It is believed to be originally inhabited by Hunters for the Ashanti King from Kumasi.

 These Hunters originally settled in the region after they found that there were lots of elephants in the region which could be hunted for the Ashanti King.The
name of the King is Oti Ampem.Currently,the chief of the town is no more(dead).

The occupation of the people in the town is large scale tomatoes farming.Techimantia is one of the largest towns in the region but there are few productive or
government work in the town.This was attributed to the curse from Okomfo Anokye of the Ashanti Kingdom.
</item 7>

<item 8>
Dodi Papase
Dodi Papase is a town in the Volta Region of Ghana.

 With a population of approximately 5,254 ,Dodi Papase is the second-most-populous city in the Volta region of Ghana.

 It is located in eastern Ghana on the banks of the Asukawkaw River and is known for the Dodi Papase Community Secondary School, a second cycle institution
(senior high school).
</item 8>

<item 9>
Tafo
Tafo is a town in Kumasi Metropolitan District in the Ashanti Region of Ghana near the regional capital Kumasi.

 Tafo is the thirtieth most populous settlement in Ghana, in terms of population, with a population of 60,919 people.

 Because of the town's population and housing development in recent years, it is debatable whether Tafo is still regarded as a separate town, or already a
suburb of Kumasi, the capital of the Ashanti region.

 The town is near Kumasi, with a distance of approximately 3.3 kilometers to the center of a similar name sounding village named New Tafo and must be
distinguished from Tafo.

 Tarkwa is located just 4.6 km away from Tafo.

 The city center of Kumasi is located approximately 9.8 kilometers away.

 Tafo is one of the urban constituencies of the Kumasi Metropolitan Assembly, the town's parliamentary candidate shall have one direct seat to the Parliament of
Ghana.
</item 9>

<item 10>
Akrofuom (Ghana parliament constituency)
Akrofuom is one of the constituencies represented in the Parliament of Ghana.

 It elects one Member of Parliament (MP) by the first past the post system of election.

 Akrofuom is located in the Obuasi Municipal district of the Ashanti Region of Ghana.
</item 10>

<item 11>
Eric Aghimien
Eric Enomamien Aghimien is a Nigerian director, producer, screenwriter and editor.

 His debut feature film, "A Mile from Home" won awards at both the 2014 Africa Magic Viewers Choice Awards and the 10th Africa Movie Academy Awards.
</item 11>

<item 12>
Amka
Amka (Hebrew: עַמְקָה‎ ), also known in Arabic as Amqa (Arabic: عمقا‎ ‎ ), is a moshav in the Matte Asher Regional Council of Israel's Northern District, near
Acre.

 The location of the moshav roughly corresponds the former Arab village, depopulated during the 1948 Arab–Israeli War.

 Yemenite Jews, who arrived from the southern Arab country of Yemen, founded the village's successor Amka in 1949.

 In 2016 its population was 706 .
</item 12>

<item 13>
Obuasi Municipal District
The Obuasi Municipality District is one of the twenty-seven (27) districts of the Ashanti Region of Ghana.

 The capital of the Obuasi Municipality is Obuasi.
</item 13>

<item 14>
Ashanti Region
The Ashanti Region is located in south Ghana and is third largest of 10 administrative regions, occupying a total land surface of 24389 km2 or 10.2 per cent of
the total land area of Ghana.

 In terms of population, however, it is the most populated region with a population of 4,780,380 according to the 2010 census, accounting for 19.4% of Ghana’s
total population.

 The Ashanti Region is known for its major gold bar and cocoa production.

 The largest city and regional capital is Kumasi.
</item 14>

<item 15>
Lagos
Lagos initially emerged as a port city which originated on a collection of islands, which are contained in the present day Local Government Areas (LGAs) of
Lagos Island, Eti-Osa, Amuwo-Odofin and Apapa; the islands are separated by creeks, fringing the southwest mouth of Lagos Lagoon, while protected from the
Atlantic Ocean by barrier islands and long sand spits such as Bar Beach, which stretch up to 100 km east and west of the mouth.

 Due to rapid urbanization, the city expanded to the west of the lagoon to include areas in the present day Lagos Mainland, Ajeromi-Ifelodun and Surulere.

 This led to the classification of Lagos into two main areas - the Island, which was the initial city of Lagos, before it expanded into the area known as the
Mainland.

 This city area was governed directly by the Federal Government through the "Lagos City Council", until the creation of Lagos State in 1967, which led to the
splitting of Lagos city into the present day seven Local Government Areas (LGAs), and an addition of other towns (which now make up 13 LGAs) from the then
Western Region, to form the state.
</item 15>

<item 16>
Al Khor (city)
Al Khor is a coastal city in northern Qatar, located 50 kilometres north of the capital, Doha.

 It is the capital city of the municipality of Al Khor.

 The name of the city means creek in Arabic as the town is located on a creek.

 Al Khor is home to many employees of the oil industry due to its proximity to Qatar's northern oil and natural gas fields, and due to its proximity to the Ras
Laffan Industrial City.
</item 16>

<item 17>
Ghorahi
Ghorahi (Nepali: घोराही उपमहानगरपालिका) is the largest sub-metropolitan and seventh largest city of Nepal.

 The city (formerly Tribhuvannagar) lies in Province no 5 in Mid-Western part of Nepal .

It is the largest city of Dang Deukhuri District of southwest Nepal.

 Located in the Inner Terai region, it lies 413 kilometres (257 mi) south-west of Nepal's capital Kathmandu and is one of the "Counter Magnets" being developed
as an alternative centre of growth to help ease the migration and population explosion in the Kathmandu metropolitan area.It is the largest city of Rapti Region
and is surrounded by the Sivalik in the south and Mahabharat range of Hills in the north.
</item 17>

<item 18>
Western Region (Ghana)
The Western Region is located in south Ghana, spreads from the Ivory Coast border in the west to the Central region in the east, includes the capital and large
twin city of Sekondi-Takoradi on the coast, coastal Axim, and a hilly inland area including Elubo.

 It includes Ghana's southernmost location, Cape Three Points, where crude oil was discovered in commercial quantities in June 2007.

 The Western Region enjoys a long coastline that stretches from South Ghana's border with Ivory Coast to the Western region's boundary with the Central Region
on the east.
</item 18>

<item 19>
Prempeh College
Prempeh College is an elite public secondary school for boys located in Kumasi, the capital city of the Ashanti Region, Ghana.

 The school was founded in 1949 by the Asanteman traditional authority, the British Colonial Government, the Methodist Church of Ghana and the Presbyterian
church of Ghana.

 The School is named after King of Ashanti, (Asantehene) Sir Osei Tutu Agyeman Prempeh II, who donated the land on which the school was built.

 It is the oldest government-assisted secondary school for boys in the Ashanti and was modeled on Eton College in England.

.

 The school topped matriculation at the Kwame Nkrumah University of Science and Technology in 2004 with 441 students admitted and in 2012, with 296 students
from the college admitted, and is considered to be one of the best secondary schools in Ghana.

 The School has won the National robotics championships a record three times between 2013 and 2016 and currently is the only school from Africa to have won the
International robofest World Championships.
</item 19>

<item 20>
Knitting Factory Records
Knitting Factory Records is an independent American music label that is notable for promoting a variety of artists, including the music of deceased Nigerian
political activist Fela Kuti.

 The label promotes a variety of music artists including Ages and Ages, Ash Black Bufflo, Cuong Vu, Graham Haynes, Femi Kuti, Gary Lucas, Lumerians, Thomas
Chapin, Patrolled By Radar, Joe Morris, Rachid Taha, Seun Kuti, and Shilpa Ray and her Happy Hookers.
</item 20>
=== END ITEM id=1af34e70ad9f942b ===

=== ITEM id=54f6ec6f90331457 ===
Gold sentences and facts:
Sentence 0: The total number of languages natively spoken in Africa is variously estimated ( depending on the delineation of language vs. dialect ) at between 1,250 to 2,100 , and by some counts at `` over 3,000 '' , Nigeria alone has over 500 languages ( according to the count of SIL Ethnologue ) , one of the greatest concentrations of linguistic diversity in the world .
  Fact 0.0: The total number of languages natively spoken in Africa is variously estimated at between 1,250 and 2,100, depending on the delineation of language vs. dialect.
  Fact 0.1: Some counts put the number of languages natively spoken in Africa at 'over 3,000'.
  Fact 0.2: Nigeria alone has over 500 languages, according to the count of SIL Ethnologue.
  Fact 0.3: Nigeria is one of the greatest concentrations of linguistic diversity in the world.

Retrieved items:
<item 1>
Languages of Africa
Languages of Africa - wikipedia Languages of Africa Jump to : navigation , search The traditional language families spoken in Africa : Afroasiatic Nilo -
Saharan Niger -- Congo Bantu Khoisan Indo - European Austronesian The languages of Africa are divided into six major language families : Afroasiatic languages
are spread throughout Western Asia , North Africa , the Horn of Africa and parts of the Sahel . Austronesian languages are spoken in Madagascar . Indo -
European languages are spoken in South Africa and Namibia ( Afrikaans , English , German ) and are used as lingua francas in the former colonies of Britain (
English ) , former colonies of France ( French ) , former colonies of Portugal ( Portuguese ) , former colonies of Spain ( Spanish ) and the current Spanish
territories of Ceuta , Melilla and the Canary Islands ( Spanish ) . Khoe languages are concentrated in the Kalahari Desert of Namibia and Botswana . Niger --
Congo languages ( Bantu and non-Bantu ) cover West , Central , Southeast and Southern Africa . Nilo - Saharan languages ( unity debated ) are spoken from
Tanzania to Sudan and from Chad to Mali .
</item 1>

<item 2>
Languages of Africa
700,000 Malawi , Zimbabwe English Indo - European 6,500,000 ( estimated ) see List of territorial entities where English is an official language French Indo -
European 700,330 ( estimated ) see List of territorial entities where French is an official language Fulani Niger -- Congo 25,000,000 Gikuyu Niger -- Congo
6,600,000 Hausa Afroasiatic 34,000,000 Nigeria , Niger Igbo Niger -- Congo 18,000,000 Kinyarwanda Niger -- Congo 9,800,000 Rwanda Kirundi Niger -- Congo
8,800,000 Burundi Kongo Niger -- Congo 5,600,000 recognised national language of Angola Lingala Niger -- Congo 5,500,000 national language of Democratic
Republic of the Congo Luganda Niger - Congo 4,130,000 native language of Uganda Luo Nilo - Saharan ( probable ) 4,200,000 Malagasy Austronesian 18,000,000
Madagascar Mauritian Creole Indo - European 1,135,000 native language of Mauritius Mossi Niger -- Congo 7,600,
</item 2>

<item 3>
Languages of Africa
These are generally thought to be divergent Niger -- Congo , but debate persists . Ubangian , some 70 languages , centered on the languages of the Central
African Republic ; may be Niger -- Congo Khoe , around 10 languages , the primary family of Khoisan languages of Namibia and Botswana Sandawe , an isolate of
Tanzania , possibly related to Khoe Kx'a , a language of Southern Africa Tuu , or Taa - ǃKwi , two surviving languages Hadza , an isolate of Tanzania Bangime ,
a likely isolate of Mali Jalaa , a likely isolate of Nigeria Laal , a possible isolate of Chad Khoisan is a term of convenience covering some 30 languages
spoken by around 300,000 -- 400,000 people . There are five Khoisan families that have not been shown to be related to each other : Khoe , Tuu and Kx'a , which
are found mainly in Namibia and Botswana , as well as Sandawe and Hadza of Tanzania , which are language isolates . A striking feature of Khoisan languages ,
and the reason they are often grouped together , is their use of click consonants .
</item 3>

<item 4>
Languages of Africa
5 Unclassified languages 1.4. 6 Sign languages 2 Language in Africa 2.1 Official Languages 2.2 Cross-border languages 2.3 Language change and planning 2.4
Demographics 3 Linguistic features 3.1 Phonological 3.2 Syntactic 3.3 Semantic 4 Number of speakers 5 See also 5.1 General 5.2 Works 5.3 Classifiers 6 Notes 7
References 8 External links Language groups ( edit ) Clickable map showing the traditional language families , subfamilies and major languages spoken in Africa
Most languages spoken in Africa belong to one of three large language families : Afroasiatic , Nilo - Saharan and Niger -- Congo . Another hundred belong to
small families such as Ubangian ( sometimes grouped within Niger - Congo ) and the various families called Khoisan , or the Indo - European and Austronesian
language families mainly spoken outside Africa ; the presence of the latter two dates to 2,600 and 1,500 years ago , respectively . In addition , the languages
of Africa languages include several unclassified languages and sign languages .
</item 4>

<item 5>
Languages of Africa
There are several other small families and language isolates , as well as languages that have yet to be classified . In addition , Africa has a wide variety of
sign languages , many of which are language isolates ( see below ) . The total number of languages natively spoken in Africa is variously estimated ( depending
on the delineation of language vs. dialect ) at between 1,250 to 2,100 , and by some counts at `` over 3,000 '' , Nigeria alone has over 500 languages (
according to the count of SIL Ethnologue ) , one of the greatest concentrations of linguistic diversity in the world . Around a hundred languages are widely
used for inter-ethnic communication . Arabic , Somali , Berber , Amharic , Oromo , Igbo , Swahili , Hausa , Manding , Fulani and Yoruba are spoken by tens of
millions of people . Twelve dialect clusters ( which may group up to a hundred linguistic varieties ) are spoken by 75 percent , and fifteen by 85 percent , of
Africans as a first or additional language .
</item 5>

<item 6>
Languages of Africa
000,000 Eritrea Tshiluba Niger -- Congo 6,300,000 ( 1991 ) national language of Democratic Republic of the Congo Tswana Niger -- Congo 5,800,000 South Africa ,
Botswana Umbundu Niger -- Congo 6,000,000 recognised national language of Angola Xhosa Niger -- Congo 7,600,000 South Africa , Zimbabwe Yoruba Niger -- Congo
28,000,000 Zulu Niger -- Congo 10,400,000 South Africa See also ( edit ) Africa portal Language portal General ( edit ) Languages of the African Union Writing
systems of Africa Journal of West African Languages Works ( edit ) Polyglotta Africana The Languages of Africa Classifiers ( edit ) Karl Lepsius Wilhelm Bleek
Carl Meinhof Diedrich Westermann Joseph Greenberg Notes ( edit ) Jump up ^ Heine , Bernd ; Heine , Bernd , eds. ( 2000 ) . African Languages : an Introduction .
Cambridge University Press . Jump up ^ Epstein , Edmund L. ; Kole , Robert , eds. ( 1998 ) . The Language of African Literature . Africa World Press .
</item 6>

<item 7>
Languages of Africa
135,000 native language of Mauritius Mossi Niger -- Congo 7,600,000 Recognised regional language in Burkina Faso Ndebele Niger -- Congo 1,090,000 Statuatory
national language in South Africa Northern Sotho Niger -- Congo 4,600,000 South Africa Oromo Afroasiatic 26,000,000 Ethiopia Portuguese Indo - European
13,700,000 ( estimated ) Angola , Cape Verde , Guinea - Bissau , Equatorial Guinea , Mozambique , São Tomé and Príncipe Sesotho Niger -- Congo 5,600,000 Lesotho
, South Africa , Zimbabwe Shona Niger -- Congo 14,200,000 incl . Manyika , Ndau ( 2000 -- 2006 ) Zimbabwe Somali Afroasiatic 16,600,000 Somalia Spanish Indo -
European 2,700,000 Equatorial Guinea Swahili Niger -- Congo 15,000,000 official in Tanzania , Kenya , Uganda , Rwanda national language of Democratic Republic
of Congo Tigrinya Afroasiatic 7,000,000 Eritrea Tshiluba Niger -- Congo 6,300,
</item 7>

<item 8>
Languages of Africa
In addition to the ( likely modest ) impact of borders , there are also cases of dialect levelling ( such as in Igbo and probably many others ) , koinés ( such
as N'Ko and possibly Runyakitara ) and emergence of new dialects ( such as Sheng ) . In some countries , there are official efforts to develop standardized
language versions . There are also many less widely spoken languages that may be considered endangered languages . Demographics ( edit ) Further information :
Demographics of Africa Of the 1 billion Africans ( in 2009 ) , about 17 percent speak an Arabic dialect . About 10 percent speak Swahili , the lingua franca of
Southeast Africa ; about 5 percent speak a Berber dialect ; and about 5 percent speak Hausa , which serves as a lingua franca in much of the Sahel . Other
important West African languages are Yoruba , Igbo and Fula . Major Horn of Africa languages are Amharic , Oromo and Somali . Important South African languages
are Zulu , Xhosa and Afrikaans . English , French and Portuguese are important languages in Africa .
</item 8>

<item 9>
Languages of Africa
Case , tense and other categories may be distinguished only by tone . Semantic ( edit ) Quite often , only one term is used for both animal and meat ; the word
nama or nyama for animal / meat is particularly widespread in otherwise widely divergent African languages . Number of speakers ( edit ) The following is a
table displaying the number of speakers of given languages within Africa : Language Family Native speakers ( L1 ) Official status per country Afrikaans Indo -
European 7,200,000 South Africa Akan Niger -- Congo 11,000,000 None . Government sponsored language of Ghana Amharic Afroasiatic 21,800,000 Ethiopia Arabic
Afroasiatic 150,000,000 but with separate mutually unintelligible varieties Algeria , Chad , Comoros , Djibouti , Egypt , Eritrea , Libya , Mauritania , Morocco
, Somalia , Sudan , Tunisia Berber Afroasiatic 56,000,000 ( estimated ) ( including separate unintelligible varieties ) Morocco , Algeria Chewa Niger -- Congo
9,700,000 Malawi , Zimbabwe English Indo - European 6,500,
</item 9>

<item 10>
Languages of Africa
English , French and Portuguese are important languages in Africa . About 130 million , 115 million and 30 million Africans , respectively , speak them as
either native or secondary languages . Portuguese has become the national language of Angola . Through ( among other factors ) sheer demographic weight ,
Africans are increasingly taking ownership of these three world languages and having an ever greater influence on their development and growth . Linguistic
features ( edit ) Some linguistic features are particularly common among languages spoken in Africa , whereas others are less common . Such shared traits
probably are not due to a common origin of all African languages . Instead , some may be due to language contact ( resulting in borrowing ) and specific idioms
and phrases may be due to a similar cultural background . Phonological ( edit ) Some widespread phonetic features include : certain types of consonants , such
as implosives ( / ɓa / ) , ejectives ( / kʼa / ) , the labiodental flap and in southern Africa , clicks ( / ǂa / , / ŋǃa / ) . True implosives are rare outside
Africa , and clicks and the flap almost unheard of .
</item 10>
=== END ITEM id=54f6ec6f90331457 ===
