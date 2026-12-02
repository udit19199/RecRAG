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

=== ITEM id=756dce7b83d33ff9 ===
Gold sentences and facts:
Sentence 0: Emmitt H. Ford (December 13, 1943 – November 10, 2014) was an American politician from Tennessee.
  Fact 0.0: Emmitt H. Ford was born on December 13, 1943.
  Fact 0.1: Emmitt H. Ford died on November 10, 2014.
  Fact 0.2: Emmitt H. Ford was an American politician.
  Fact 0.3: Emmitt H. Ford was from Tennessee.
Sentence 1:  He was also an uncle of former United States Congressman Harold Ford Jr.
  Fact 1.0: Emmitt H. Ford was an uncle of Harold Ford Jr.
  Fact 1.1: Harold Ford Jr. is a former United States Congressman.
Sentence 2:  He is the son of former Congressman Harold Ford Sr., who held the same seat for 22 years.
  Fact 2.0: Emmitt H. Ford is the son of Harold Ford Sr.
  Fact 2.1: Harold Ford Sr. is a former Congressman.
  Fact 2.2: Harold Ford Sr. held the same seat for 22 years.

Retrieved items:
<item 1>
Alida Rockefeller Messinger
Alida Ferry Rockefeller (born 1948) is an American philanthropist.

 She is the youngest daughter of John Davison Rockefeller III (1906–1978) and Blanchette Ferry Hooker (1909–1992), and a fourth-generation member of the
Rockefeller family.

 Her brother is former Senator John Davison "Jay" Rockefeller IV (born 1937).

 According to an account in "The New York Times", Alida was only five years old when her father began to teach her about philanthropy.

 She said:
</item 1>

<item 2>
L. R. Ford Jr.
Lester Randolph Ford Jr. (born September 23, 1927 – February 26, 2017) was an American mathematician specializing in network flow problems.

 He was the son of mathematician Lester R. Ford Sr.
</item 2>

<item 3>
John Ford (Tennessee politician)
John N. Ford (born May 3, 1942 in Memphis, Tennessee), is a former Democratic member of the Tennessee State Senate and a member of Tennessee's most prominent
African-American political family.

 He is the older brother of former U.S. Representative Harold Ford, Sr. and the uncle of former Tennessee U.S. Representative and 2006 United States Senate
candidate Harold Ford, Jr. He is a member of the Ford political family from Memphis.
</item 3>

<item 4>
Robert Philibosian
Robert Harry Philibosian (born 1940) is an American politician.

 He served as Los Angeles County District Attorney from 1982 to 1984.

 He received his B.A. in history from Stanford University and his law degree from Southwestern Law School, and was admitted to the California State Bar in 1968.

 He is now Of counsel at the law firm of Sheppard, Mullin, Richter & Hampton.
</item 4>

<item 5>
United States Senate election in Tennessee, 2006
The 2006 United States Senate election in Tennessee was held on November 7, 2006.

 The election winner, Bob Corker, served his term between January 3, 2007 and January 3, 2013.

 Corker replaced Republican Bill Frist in the Senate, who retired upon the end of his second term in 2007.

 Corker was the Republican nominee, and the Democratic nominee was Harold Ford, Jr..

 The race between Ford and Corker was one of the most competitive Senate races of 2006, with Corker winning the race by less than three percent of the vote.

 Corker was the only non-incumbent Republican to win a U.S. Senate seat in 2006.

 Since 1994, the Republican Party has held both of Tennessee's Senate seats.
</item 5>

<item 6>
Hajime Hirota
Hajime Hirota (広田 一 , Hirota Hajime , born October 10, 1968) is a Japanese politician of the Democratic Party and a former member of the House of Councillors in
the National Diet, having served two terms from 2004 until 2016.

 He previously served two terms in the Kōchi Prefectural Assembly from 1995 until 2001.
</item 6>

<item 7>
John Anderson (Maine politician)
John Anderson (1792–1853) was a Maine politician.

 Anderson served as United States Representative from Maine from 1825-1833.
</item 7>

<item 8>
Doug Ford Jr.
Douglas Bruce Ford Jr. (born November 20, 1964) is a Canadian businessman and politician in Toronto, Ontario.

 Ford was Toronto City Councillor for Ward 2 Etobicoke North in Toronto from 2010 to 2014 at the same time that his brother, Rob Ford (1969–2016), was mayor of
Toronto.

 Their father, Doug Ford Sr., was a Member of Provincial Parliament from 1995 to 1999 and founded Deco Labels and Tags, a printing business operating in Canada
and the United States.

 The business is now owned by Doug Ford Jr., who has served as company president since 2002, and his brother, Randy.
</item 8>

<item 9>
John Y. Brown Jr.
John Young Brown Jr. (born December 28, 1933) is an American politician, entrepreneur, and businessman from the U.S. state of Kentucky.

 He served as the 55th governor of Kentucky from 1979 to 1983, although he may be best known for building Kentucky Fried Chicken (KFC) into a
multimillion-dollar restaurant chain.
</item 9>

<item 10>
John D. Rockefeller III
John Davison Rockefeller III (March 21, 1906 – July 10, 1978) was a philanthropist and third-generation member of the prominent Rockefeller family.

 He was the eldest son of philanthropists John D. Rockefeller Jr. and Abby Aldrich Rockefeller.

 His siblings were Abby, Nelson, Laurance, Winthrop, and David.
</item 10>

<item 11>
Emmitt Ford
Emmitt H. Ford (December 13, 1943 – November 10, 2014) was an American politician from Tennessee.

 He represented the 86th district encompassing Shelby County from 1975–1981.

 He was also an uncle of former United States Congressman Harold Ford Jr.
</item 11>

<item 12>
Hope Aldrich Rockefeller
Hope Aldrich Rockefeller (born May 17, 1938) is an American newspaper publisher.

 She is the eldest daughter of philanthropist John Davison Rockefeller III (1906–1978) and Blanchette Ferry Hooker (1909–1992).

 Her elder brother is former Senator John Davison "Jay" Rockefeller IV (born 1937).
</item 12>

<item 13>
Gerald Ford
Gerald Rudolph Ford Jr. (born Leslie Lynch King Jr.; July 14, 1913 – December 26, 2006) was an American politician who served as the 38th President of the
United States from August 1974 to January 1977, following the resignation of Richard Nixon.

 Prior to this he served eight months as the 40th Vice President of the United States, following the resignation of Spiro Agnew.

 He was the first person appointed to the vice presidency under the terms of the 25th Amendment, and consequently the only person to have served as both Vice
President and President of the United States without being elected to executive office.

 Before his appointment to the vice presidency, Ford served 25 years as U.S. Representative from Michigan's 5th congressional district, the final nine of them
as the House Minority Leader.
</item 13>

<item 14>
Joseph Begich
Joseph R. Begich (born January 17, 1930) is an American former politician in the state of Minnesota.

 He was born in Eveleth, Minnesota.

 He is an alumnus of the Northwest School of Agriculture, and is a grain and livestock farmer.

 He served in the House of Representatives for District 6A from 1975 to 1982 and for District 6B from 1983 to 1992.

 He is married to Carolyn and has one daughter.

 He is the brother of former United States Congressman from Alaska, Nick Begich, and the uncle of former United States Senator from Alaska, Mark Begich.
</item 14>

<item 15>
Bill Clinton
William Jefferson Clinton (born William Jefferson Blythe III; August 19, 1946) is an American politician who served as the 42nd President of the United States
from 1993 to 2001.

 Prior to the presidency, he was the Governor of Arkansas during two separate terms, from 1979 to 1981, and again from 1983 to 1992.

 Before that, he served as Arkansas attorney general, from 1977 to 1979.

 A member of the Democratic Party, Clinton was ideologically a New Democrat and many of his policies reflected a centrist "Third Way" political philosophy.
</item 15>

<item 16>
John Hatton (politician)
John Edward Hatton AO (born 29 May 1933) is former Australian politician, and a National Trust of Australia nominated Australian Living Treasure.

 He was the independent member of the Legislative Assembly of the New South Wales parliament for the seat of South Coast from 1973 to 1995.

 Notably, the allegations about police corruption Hatton raised in Parliament resulted in the Wood Royal Commission.

 He is currently a social activist in his local community.
</item 16>

<item 17>
George H. W. Bush
George Herbert Walker Bush (born June 12, 1924) is an American politician who was the 41st President of the United States from 1989 to 1993 and the 43rd Vice
President of the United States from 1981 to 1989.

 A member of the Republican Party, he was previously a congressman, ambassador, and Director of Central Intelligence.

 He is the oldest living former President and Vice President.

 Previously known as simply "George Bush", since 2001, Bush has often been referred to as "George H. W. Bush", "Bush 41", "Bush the Elder", or "George Bush
Senior" to distinguish him from his eldest son, George W. Bush, the 43rd President of the United States.
</item 17>

<item 18>
Harold Ford Jr.
Harold Eugene Ford Jr. (born May 11, 1970) is an American politician and author who served five terms in the United States House of Representatives as a member
of the Democratic Party from  's 9 congressional district , centered in Memphis, from 1997 to 2007.

 He is the son of former Congressman Harold Ford Sr., who held the same seat for 22 years.

 In 2006, Ford made an unsuccessful bid for the US Senate seat vacated by retiring Bill Frist.

 He is a member of the Ford political family from Memphis.

 Ford was the last chairman of the Democratic Leadership Council (DLC).
</item 18>

<item 19>
George McKelvey (mayor)
George M. McKelvey is an American politician.

 A Democrat, he served two terms as Mayor of Youngstown, Ohio, from 1998 to 2005.

 Prior to serving as mayor, he served two terms as the Treasurer of Mahoning County.

 He has also been a teacher, school administrator and city council member in Youngstown.
</item 19>

<item 20>
Ophelia Ford
Ophelia Ford (born July 5, 1950) was a member of the Tennessee Senate.

 She is the younger sister of former state senator John Ford and former Congressman Harold Ford, Sr., and the aunt of former Congressman Harold Ford, Jr. She
represented Senate District 29, which covers South Memphis and North Memphis.
</item 20>
=== END ITEM id=756dce7b83d33ff9 ===

=== ITEM id=82ebe1340f4b0e98 ===
Gold sentences and facts:
Sentence 0: Eriogonum is the scientific name for a genus of flowering plants in the family Polygonaceae.
  Fact 0.0: Eriogonum is the scientific name for a genus of flowering plants.
  Fact 0.1: The genus Eriogonum is in the family Polygonaceae.
Sentence 1: Aloinopsis is a genus of ice plants from South Africa.
  Fact 1.0: Aloinopsis is a genus of ice plants.
  Fact 1.1: The Aloinopsis ice plants come from South Africa.

Retrieved items:
<item 1>
Cassiope lycopodioides
Cassiope lycopodioides, Haida Gwaii mountain-heather or clubmoss mountain heather, is a plant species native to southern Alaska, British Columbia, and the US
State of Washington.

 It is found on rocky slopes in arctic and alpine tundra at elevations up to 2000 m.

 In Washington, it is reported only from King County.

 The specific epithet ""lycopodioides"" refers to the plant's superficial resemblance to some species of clubmoss "(Lycopodium" sensu lato).
</item 1>

<item 2>
Alopecurus
Alopecurus, or foxtail grass, is a common and widespread genus of plants in the grass family.

 It is common across temperate and subtropical parts of Eurasia, northern Africa, and the Americas, as well as naturalized in Australia and on various islands.
</item 2>

<item 3>
Aizoaceae
Aizoaceae (the fig-marigold family) is a large family of dicotyledonous flowering plants containing 135 genera and about 1900 species.

 They are commonly known as stone plants or carpet weeds.

 They are often called vygies in South Africa and New Zealand.

 Species that resemble stones or pebbles are sometimes called mesembs.

 Several species are known as ice plants because of the glistening globular bladder cells covering their stems, fruit and leaves, "... they sparkle like ice
crystals."
</item 3>

<item 4>
Huernia
The genus Huernia (family Apocynaceae, subfamily Asclepiadoideae) consists of stem succulents from Eastern and Southern Africa, first described as a genus in
1810.

 The flowers are five-lobed, usually somewhat more funnel- or bell-shaped than in the closely related genus "Stapelia", and often striped vividly in contrasting
colours or tones, some glossy, others matt and wrinkled depending on the species concerned.

 To pollinate, the flowers attract flies by emitting a scent similar to that of carrion.

 The genus is considered close to the genera "Stapelia" and "Hoodia".

 The name is in honour of Justin Heurnius (1587–1652) a Dutch missionary who is reputed to have been the first collector of South African Cape plants.

 His name was actually mis-spelt by the collector.
</item 4>

<item 5>
Aloinopsis
Aloinopsis is a genus of ice plants from South Africa.
</item 5>

<item 6>
Agastache urticifolia
Agastache urticifolia is a species of flowering plant in the mint family known by the common name nettleleaf giant hyssop or horse mint.

 It is native to western North America from British Columbia to California to Colorado, where it grows in many habitat types.

 This is an aromatic perennial herb growing an erect stem with widely spaced leaves, each lance-shaped to nearly triangular and toothed.

 The leaves are up to 8 centimeters long and 7 wide.

 The inflorescence is a dense spike of many flowers.

 Each flower has long sepals tipped with bright purple and tubular corollas in shades of pink and purple.

 The fruit is a light brown, fuzzy nutlet about 2 millimeters long.

 The plant was used medicinally by several Native American groups, especially the leaves.
</item 6>

<item 7>
Bognera
Bognera is a monotypic genus of flowering plants in the Araceae family.

 The single species that makes up the genus is Bognera recondita.

 The word "recondita" means "hidden" referring to the fact that the plant is only found in remote areas of Amazonian Brazil near the Peruvian border.

 The species was discovered in the late 1970s and was originally placed in the genus "Ulearum".

 In 1984 a new genus, "Bognera" named after the German Aroid specialist Josef Bogner, was created for it.

 "Bognera" is believed to be closely related to "Dieffenbachia".
</item 7>

<item 8>
Conicosia
Conicosia is a genus of succulent plants in the ice plant family native to southern Africa.

 They are known commonly as narrow-leafed ice plants.

 These are relatively short-lived perennials with underground stems and tentacle-shaped, dull-pointed triangular leaves.

 They bear large tubular flowers often exceeding 10 centimeters in width, with up to 250 fringelike petals arranged in a ring around a center with hundreds of
stamens.

 The fruit is a capsule which opens when it gets wet, slowly releasing the hundreds of tiny seeds as they fall out of its drying flesh.
</item 8>

<item 9>
Anigozanthos preissii
Anigozanthos preissii, the Albany cat's paw, is a herbaceous plant species in the family Haemodoraceae, endemic to Western Australia.
</item 9>

<item 10>
Eriogonum crosbyae
Eriogonum crosbyae is a species of wild buckwheat known by the common name Crosby's buckwheat.

 It is native to southcentral Oregon and northwestern Nevada in the United States.

 Some treatments include plants in Montana and Idaho as members of this species.

 This plant was first discovered in the Guano Valley in Lake County, Oregon, in 1978 by Bureau of Land Management botanist Virginia Crosby, and it was named for
her in 1981.
</item 10>

<item 11>
Eriogonum diclinum
Eriogonum diclinum is a species of wild buckwheat known by the common name Jaynes Canyon buckwheat.

 It is native to the Klamath Mountains of northern California and southern Oregon, where it is an uncommon member of plant communities on serpentine soils.

 This is a small dioecious shrub forming low, thick mats rarely exceeding 20 centimeters in height.

 The curving, oval-shaped leaves are woolly and greenish gray in color, growing up to two centimeters long.

 The plant flowers in yellow to reddish rounded inflorescences, male plants producing clusters of staminate flowers, and female plants producing larger clusters
of pistillate flowers.
</item 11>

<item 12>
Bothriochloa ischaemum
Bothriochloa ischaemum is a species of perennial grass in the family Poaceae, found throughout much of the world.

 It is commonly known as yellow bluestem.

 Two varieties are recognized, of which "Bothriochloa ischaemum" var.

 "ischaemum" is native to Europe, Asia, and Africa and naturalized elsewhere, and var.

 "songarica" is native to Asia and naturalized elsewhere.

 Var.

 "songarica" is an invasive weed in Texas, where it is known as "King Ranch bluestem"; it has displaced native grasses in large areas of central and south
Texas.
</item 12>

<item 13>
Ericaceae
The Ericaceae are a family of flowering plants, commonly known as the heath or heather family, found most commonly in acid and infertile growing conditions.

 The family is large, with c. 4250 known species spread across 124 genera, making it the 14th most species-rich family of flowering plants.

 The many well-known and economically important members of the Ericaceae include the cranberry, blueberry, huckleberry, rhododendron (including azaleas), and
various common heaths and heathers ("Erica", "Cassiope", "Daboecia", and "Calluna" for example).
</item 13>

<item 14>
Eryngium
Eryngium is a genus of flowering plants in the family Apiaceae.

 There are about 250 species.

 The genus has a cosmopolitan distribution, with the center of diversity in South America.

 Common names include eryngo and amethyst sea holly (though the genus is not related to the true hollies, "Ilex").
</item 14>

<item 15>
Eucryphia
Eucryphia is a small genus of trees and large shrubs native to the south temperate regions of South America and coastal eastern Australia.

 Sometimes placed in a family of their own, the Eucryphiaceae, more recent classifications place them in the Cunoniaceae.

 There are seven species, two in South America and five in Australia, and several named hybrids.

 They are mostly evergreen though one species ("E. glutinosa") is usually deciduous.
</item 15>

<item 16>
Alismataceae
The water-plantains (Alismataceae) are a family of flowering plants, comprising 11 genera and between 85 and 95 species.

 The family has a cosmopolitan distribution, with the greatest number of species in temperate regions of the Northern Hemisphere.

 Most of the species are herbaceous aquatic plants growing in marshes and ponds.
</item 16>

<item 17>
Arnebia
Arnebia is a genus of flowering plants in the family Boraginaceae.
</item 17>

<item 18>
Eriogonum
Eriogonum is the scientific name for a genus of flowering plants in the family Polygonaceae.

 The genus is found in North America and is known as wild buckwheat.

 This is a highly species-rich genus, and indications are that active speciation is continuing.

 It includes some common wildflowers such as the California buckwheat ("Eriogonum fasciculatum").
</item 18>

<item 19>
Yucca aloifolia
Yucca aloifolia is the type species for the genus Yucca.

 Common names include aloe yucca, dagger plant, and Spanish bayonet.

 It grows in sandy soils, especially on sand dunes along the coast.

 "Yucca aloifolia" is native to the Atlantic and Gulf Coasts of the United States from southern Virginia south to Florida and west to the Texas Gulf Coast, to
Mexico along the Yucatán coast, and to Bermuda, and parts of the Caribbean.

 Normally Yucca aloifolia is grown in USDA zones 8 through 11.

 Yucca aloifolia is a popular landscape plant in beach areas along the lower East Coast from Virginia to Florida.
</item 19>

<item 20>
Eriogonum heracleoides
Eriogonum heracleoides (common names parsnipflower buckwheat, whorled buckwheat, and Wyeth buckwheat) has many flowering clusters that are cream or off-white in
color.

 Its usual habitat is rocky areas such as sagebrush deserts and Ponderosa pine forests.

 Parsnipflower buckwheat is in the genus "Eriogonum" and the family Polygonaceae which is a family of plants known as the "knotweed family".

 It inhabits much of the western part of the United States.
</item 20>
=== END ITEM id=82ebe1340f4b0e98 ===

=== ITEM id=f47d059c85c493fa ===
Gold sentences and facts:
Sentence 0: Simplified reaction : C H O ( s ) + 6 O ( g ) → 6 CO ( g ) + 6 H O ( l ) + heat ΔG = − 2880 kJ per mol of C H O
  Fact 0.0: The simplified reaction is C H O (s) + 6 O (g) → 6 CO (g) + 6 H O (l) + heat.
  Fact 0.1: The free energy change ΔG is −2880 kJ per mol of C H O.

Retrieved items:
<item 1>
Cellular respiration
Glycolysis can be literally translated as `` sugar splitting '' . Oxidative decarboxylation of pyruvate Main article : Pyruvate decarboxylation Pyruvate is
oxidized to acetyl - CoA and CO by the pyruvate dehydrogenase complex ( PDC ) . The PDC contains multiple copies of three enzymes and is located in the
mitochondria of eukaryotic cells and in the cytosol of prokaryotes . In the conversion of pyruvate to acetyl - CoA , one molecule of NADH and one molecule of CO
is formed . Citric acid cycle Main article : Citric acid cycle This is also called the Krebs cycle or the tricarboxylic acid cycle . When oxygen is present ,
acetyl - CoA is produced from the pyruvate molecules created from glycolysis . Once acetyl - CoA is formed , aerobic or anaerobic respiration can occur . When
oxygen is present , the mitochondria will undergo aerobic respiration which leads to the Krebs cycle .
</item 1>

<item 2>
Cellular respiration
Glycolysis pay - off phase Substrate - level phosphorylation 2 NADH 3 or 5 Oxidative phosphorylation : Each NADH produces net 1.5 ATP ( instead of usual 2.5 )
due to NADH transport over the mitochondrial membrane Oxidative decarboxylation of pyruvate 2 NADH 5 Oxidative phosphorylation Krebs cycle Substrate - level
phosphorylation 6 NADH 15 Oxidative phosphorylation 2 FADH Oxidative phosphorylation Total yield 30 or 32 ATP From the complete oxidation of one glucose
molecule to carbon dioxide and oxidation of all the reduced coenzymes . Although there is a theoretical yield of 38 ATP molecules per glucose during cellular
respiration , such conditions are generally not realized because of losses such as the cost of moving pyruvate ( from glycolysis ) , phosphate , and ADP (
substrates for ATP synthesis ) into the mitochondria . All are actively transported using carriers that utilize the stored energy in the proton electrochemical
gradient .
</item 2>

<item 3>
Cellular respiration
Biology textbooks often state that 38 ATP molecules can be made per oxidised glucose molecule during cellular respiration ( 2 from glycolysis , 2 from the Krebs
cycle , and about 34 from the electron transport system ) . However , this maximum yield is never quite reached because of losses due to leaky membranes as well
as the cost of moving pyruvate and ADP into the mitochondrial matrix , and current estimates range around 29 to 30 ATP per glucose . Aerobic metabolism is up to
15 times more efficient than anaerobic metabolism ( which yields 2 molecules ATP per 1 molecule glucose ) . However some anaerobic organisms , such as
methanogens are able to continue with anaerobic respiration , yielding more ATP by using other inorganic molecules ( not oxygen ) as final electron acceptors in
the electron transport chain . They share the initial pathway of glycolysis but aerobic metabolism continues with the Krebs cycle and oxidative phosphorylation
. The post-glycolytic reactions take place in the mitochondria in eukaryotic cells , and in the cytoplasm in prokaryotic cells . Aerobic respiration summed up 1
.
</item 3>

<item 4>
Cellular respiration
Lactate can also be used as an indirect precursor for liver glycogen . During recovery , when oxygen becomes available , NAD+ attaches to hydrogen from lactate
to form ATP . In yeast , the waste products are ethanol and carbon dioxide . This type of fermentation is known as alcoholic or ethanol fermentation . The ATP
generated in this process is made by substrate - level phosphorylation , which does not require oxygen . Fermentation is less efficient at using the energy from
glucose : only 2 ATP are produced per glucose , compared to the 38 ATP per glucose nominally produced by aerobic respiration . This is because the waste
products of fermentation still contain chemical potential energy that can be released by oxidation . Ethanol , for example , can be burned in an internal
combustion engine like gasoline . Glycolytic ATP , however , is created more quickly . For prokaryotes to continue a rapid growth rate when they are shifted
from an aerobic environment to an anaerobic environment , they must increase the rate of the glycolytic reactions .
</item 4>

<item 5>
Cellular respiration
Isocitrate is modified to become α - ketoglutarate ( 5 carbons ) , succinyl - CoA , succinate , fumarate , malate , and , finally , oxaloacetate . The net gain
of high - energy compounds from one cycle is 3 NADH , 1 FADH , and 1 GTP ; the GTP may subsequently be used to produce ATP . Thus , the total yield from 1
glucose molecule ( 2 pyruvate molecules ) is 6 NADH , 2 FADH , and 2 ATP . Oxidative phosphorylation Main articles : Oxidative phosphorylation , Electron
transport chain , Electrochemical gradient , and ATP synthase In eukaryotes , oxidative phosphorylation occurs in the mitochondrial cristae . It comprises the
electron transport chain that establishes a proton gradient ( chemiosmotic potential ) across the boundary of inner membrane by oxidizing the NADH produced from
the Krebs cycle . ATP is synthesized by the ATP synthase enzyme when the chemiosmotic gradient is used to drive the phosphorylation of ADP .
</item 5>

<item 6>
Cellular respiration
The pyruvate is not transported into the mitochondrion , but remains in the cytoplasm , where it is converted to waste products that may be removed from the
cell . This serves the purpose of oxidizing the electron carriers so that they can perform glycolysis again and removing the excess pyruvate . Fermentation
oxidizes NADH to NAD+ so it can be re-used in glycolysis . In the absence of oxygen , fermentation prevents the buildup of NADH in the cytoplasm and provides
NAD+ for glycolysis . This waste product varies depending on the organism . In skeletal muscles , the waste product is lactic acid . This type of fermentation
is called lactic acid fermentation . In strenuous exercise , when energy demands exceed energy supply , the respiratory chain can not process all of the
hydrogen atoms joined by NADH . During anaerobic glycolysis , NAD+ regenerates when pairs of hydrogen combine with pyruvate to form lactate . Lactate formation
is catalyzed by lactate dehydrogenase in a reversible reaction .
</item 6>

<item 7>
Cellular respiration
Mitochondrial outer membrane is omitted . According to some of newer sources the ATP yield during aerobic respiration is not 36 -- 38 , but only about 30 -- 32
ATP molecules / 1 molecule of glucose , because : ATP : NADH + H and ATP : FADH ratios during the oxidative phosphorylation appear to be not 3 and 2 , but 2.5
and 1.5 respectively . Unlike in the substrate - level phosphorylation , the stoichiometry here is difficult to establish . ATP synthase produces 1 ATP / 3 H.
However the exchange of matrix ATP for cytosolic ADP and Pi ( antiport with OH or symport with H ) mediated by ATP -- ADP translocase and phosphate carrier
consumes 1 H / 1 ATP as a result of regeneration of the transmembrane potential changed during this transfer , so the net ratio is 1 ATP : 4 H . The
mitochondrial electron transport chain proton pump transfers across the inner membrane 10 H / 1 NADH + H ( 4 + 2 + 4 ) or 6 H / 1 FADH ( 2 + 4 ) .
</item 7>

<item 8>
Photosynthesis
Under these conditions , CO will decrease and oxygen gas , produced by the light reactions of photosynthesis , will increase , causing an increase of
photorespiration by the oxygenase activity of ribulose - 1 , 5 - bisphosphate carboxylase / oxygenase and decrease in carbon fixation . Some plants have evolved
mechanisms to increase the CO concentration in the leaves under these conditions . Main article : C4 carbon fixation Plants that use the C carbon fixation
process chemically fix carbon dioxide in the cells of the mesophyll by adding it to the three - carbon molecule phosphoenolpyruvate ( PEP ) , a reaction
catalyzed by an enzyme called PEP carboxylase , creating the four - carbon organic acid oxaloacetic acid . Oxaloacetic acid or malate synthesized by this
process is then translocated to specialized bundle sheath cells where the enzyme RuBisCO and other Calvin cycle enzymes are located , and where CO released by
decarboxylation of the four - carbon acids is then fixed by RuBisCO activity to the three - carbon 3 - phosphoglyceric acids .
</item 8>

<item 9>
Cellular respiration
Contents ( hide ) 1 Aerobic respiration 1.1 Aerobic respiration summed up 1.2 Glycolysis 1.3 Oxidative decarboxylation of pyruvate 1.4 Citric acid cycle 1.5
Oxidative phosphorylation 2 Efficiency of ATP production 3 Fermentation 4 Anaerobic respiration 5 See also 6 References 7 External links Aerobic respiration
Aerobic respiration ( red arrows ) is the main means by which both fungi and animals utilize chemical energy in the form of organic compounds that were
previously created through photosynthesis ( green arrow ) . Aerobic respiration requires oxygen ( O ) in order to create ATP . Although carbohydrates , fats ,
and proteins are consumed as reactants , it is the preferred method of pyruvate breakdown in glycolysis and requires that pyruvate enter the mitochondria in
order to be fully oxidized by the Krebs cycle .
</item 9>

<item 10>
Cellular respiration
However , if oxygen is not present , fermentation of the pyruvate molecule will occur . In the presence of oxygen , when acetyl - CoA is produced , the molecule
then enters the citric acid cycle ( Krebs cycle ) inside the mitochondrial matrix , and is oxidized to CO while at the same time reducing NAD to NADH . NADH can
be used by the electron transport chain to create further ATP as part of oxidative phosphorylation . To fully oxidize the equivalent of one glucose molecule ,
two acetyl - CoA must be metabolized by the Krebs cycle . Two waste products , H O and CO , are created during this cycle . The citric acid cycle is an 8 - step
process involving 18 different enzymes and co-enzymes . During the cycle , acetyl - CoA ( 2 carbons ) + oxaloacetate ( 4 carbons ) yields citrate ( 6 carbons )
, which is rearranged to a more reactive form called isocitrate ( 6 carbons ) .
</item 10>

<item 11>
Cellular respiration
The electrons are finally transferred to exogenous oxygen and , with the addition of two protons , water is formed . Efficiency of ATP production The table
below describes the reactions involved when one glucose molecule is fully oxidized into carbon dioxide . It is assumed that all the reduced coenzymes are
oxidized by the electron transport chain and used for oxidative phosphorylation . Step coenzyme yield ATP yield Source of ATP Glycolysis preparatory phase − 2
Phosphorylation of glucose and fructose 6 - phosphate uses two ATP from the cytoplasm .
</item 11>

<item 12>
Cellular respiration
During the pay - off phase of glycolysis , four phosphate groups are transferred to ADP by substrate - level phosphorylation to make four ATP , and two NADH are
produced when the pyruvate are oxidized . The overall reaction can be expressed this way : Glucose + 2 NAD + 2 P + 2 ADP → 2 pyruvate + 2 NADH + 2 ATP + 2 H + 2
H O + heat Starting with glucose , 1 ATP is used to donate a phosphate to glucose to produce glucose 6 - phosphate . Glycogen can be converted into glucose 6 -
phosphate as well with the help of glycogen phosphorylase . During energy metabolism , glucose 6 - phosphate becomes fructose 6 - phosphate . An additional ATP
is used to phosphorylate fructose 6 - phosphate into fructose 1 , 6 - disphosphate by the help of phosphofructokinase . Fructose 1 , 6 - diphosphate then splits
into two phosphorylated molecules with three carbon chains which later degrades into pyruvate .
</item 12>

<item 13>
Cellular respiration
5 ATP ( if glycerol phosphate shuttle transfers hydrogen atoms ) or 2 × 2.5 ATP ( malate - aspartate shuttle ) 2 NADH + H from the oxidative decarboxylation of
pyruvate and 6 from Krebs cycle : 8 × 2.5 ATP 2 FADH from the Krebs cycle : 2 × 1.5 ATP Altogether this gives 4 + 3 ( or 5 ) + 20 + 3 = 30 ( or 32 ) ATP per
molecule of glucose The total ATP yield in ethanol or lactic acid fermentation is only 2 molecules coming from glycolysis , because pyruvate is not transferred
to the mitochondrion and finally oxidized to the carbon dioxide ( CO ) , but reduced to ethanol or lactic acid in the cytoplasm . Fermentation Main article :
Fermentation Without oxygen , pyruvate ( pyruvic acid ) is not metabolized by cellular respiration but undergoes a process of fermentation .
</item 13>

<item 14>
Cellular respiration
So the final stoichiometry is 1 NADH + H : 10 H : 10 / 4 ATP = 1 NADH + H : 2.5 ATP 1 FADH : 6 H : 6 / 4 ATP = 1 FADH : 1.5 ATP ATP : NADH + H coming from
glycolysis ratio during the oxidative phosphorylation is 1.5 , as for FADH , if hydrogen atoms ( 2H + 2e ) are transferred from cytosolic NADH + H to
mitochondrial FAD by the glycerol phosphate shuttle located in the inner mitochondrial membrane . 2.5 in case of malate - aspartate shuttle transferring
hydrogen atoms from cytosolic NADH + H to mitochondrial NAD So finally we have , per molecule of glucose Substrate - level phosphorylation : 2 ATP from
glycolysis + 2 ATP ( directly GTP ) from Krebs cycle Oxidative phosphorylation 2 NADH + H from glycolysis : 2 × 1.5 ATP ( if glycerol phosphate shuttle
transfers hydrogen atoms ) or 2 × 2.
</item 14>

<item 15>
Cellular respiration
The NADH pulls the enzyme 's electrons to send through the electron transport chain . The electron transport chain pulls H ions through the chain . From the
electron transport chain , the released hydrogen ions make ADP for an end result of 32 ATP . O attracts itself to the left over electron to make water . Lastly
, ATP leaves through the ATP channel and out of the mitochondria . Main article : Glycolysis Glycolysis is a metabolic pathway that takes place in the cytosol
of cells in all living organisms . This pathway can function with or without the presence of oxygen . In humans , aerobic conditions produce pyruvate and
anaerobic conditions produce lactate . In aerobic conditions , the process converts one molecule of glucose into two molecules of pyruvate ( pyruvic acid ) ,
generating energy in the form of two net molecules of ATP . Four molecules of ATP per glucose are actually produced , however , two are consumed as part of the
preparatory phase . The initial phosphorylation of glucose is required to increase the reactivity ( decrease its stability ) in order for the molecule to be
cleaved into two pyruvate molecules by the enzyme aldolase .
</item 15>

<item 16>
Cellular respiration
Obviously this reduces the theoretical efficiency of the whole process and the likely maximum is closer to 28 -- 30 ATP molecules . In practice the efficiency
may be even lower because the inner membrane of the mitochondria is slightly leaky to protons . Other factors may also dissipate the proton gradient creating an
apparently leaky mitochondria . An uncoupling protein known as thermogenin is expressed in some cell types and is a channel that can transport protons . When
this protein is active in the inner membrane it short circuits the coupling between the electron transport chain and ATP synthesis . The potential energy from
the proton gradient is not used to make ATP but generates heat . This is particularly important in brown fat thermogenesis of newborn and hibernating mammals .
Stoichiometry of aerobic respiration and most known fermentation types in eucaryotic cell . Numbers in circles indicate counts of carbon atoms in molecules , C6
is glucose C H O , C1 carbon dioxide CO . Mitochondrial outer membrane is omitted .
</item 16>

<item 17>
Photosynthesis
This process , called photorespiration , uses energy , but does not produce sugars . RuBisCO oxygenase activity is disadvantageous to plants for several reasons
: One product of oxygenase activity is phosphoglycolate ( 2 carbon ) instead of 3 - phosphoglycerate ( 3 carbon ) . Phosphoglycolate can not be metabolized by
the Calvin - Benson cycle and represents carbon lost from the cycle . A high oxygenase activity , therefore , drains the sugars that are required to recycle
ribulose 5 - bisphosphate and for the continuation of the Calvin - Benson cycle . Phosphoglycolate is quickly metabolized to glycolate that is toxic to a plant
at a high concentration ; it inhibits photosynthesis . Salvaging glycolate is an energetically expensive process that uses the glycolate pathway , and only 75 %
of the carbon is returned to the Calvin - Benson cycle as 3 - phosphoglycerate . The reactions also produce ammonia ( NH ) , which is able to diffuse out of the
plant , leading to a loss of nitrogen .
</item 17>

<item 18>
Cellular respiration
For multicellular organisms , during short bursts of strenuous activity , muscle cells use fermentation to supplement the ATP production from the slower aerobic
respiration , so fermentation may be used by a cell even before the oxygen levels are depleted , as is the case in sports that do not require athletes to pace
themselves , such as sprinting . Anaerobic respiration Main article : Anaerobic respiration Cellular respiration is the process by which biological fuels are
oxidised in the presence of an inorganic electron acceptor ( such as oxygen ) to produce large amounts of energy , to drive the bulk production of ATP .
Anaerobic respiration is used by some microorganisms in which neither oxygen ( aerobic respiration ) nor pyruvate derivatives ( fermentation ) is the final
electron acceptor . Rather , an inorganic acceptor such as sulfate or nitrate is used . Such organisms are typically found in unusual places such as underwater
caves or near hydrothermal vents at the bottom of the ocean .
</item 18>

<item 19>
Cellular respiration
Aerobic respiration summed up 1 . Glycolysis : -- - 2 ATPs + Glucose → 2 Pyruvic Acid + 4 Hydrogen + 4 ATPs 2 . Formation of Acetyl CoA : -- - 2 Pyruvic Acid +
2 CoA → 2 Acetyl CoA + 2 Carbon Dioxide + 2 Hydrogen 3 . Krebs Cycle : -- - 2 Acetyl CoA + 3 O2 → 6 Hydrogen + 4 Carbon Dioxide + 2 ATPs 4 . Electron Transport
System : -- - 12 Hydrogen + 3 O2 → 6 Water + 32 ATPs Overall Reaction : -- - Glucose + 6 O2 → 6 Carbon Dioxide + 6 Water + 36 ATPs Glycolysis Out of the
cytoplasm it goes into the Krebs cycle with the acetyl CoA . It then mixes with CO and makes 2 ATP , NADH , and FADH . From there the NADH and FADH go into the
NADH reductase , which produces the enzyme .
</item 19>

<item 20>
Cellular respiration
The products of this process are carbon dioxide and water , but the energy transferred is used to break bonds in ADP as the third phosphate group is added to
form ATP ( adenosine triphosphate ) , by substrate - level phosphorylation , NADH and FADH Simplified reaction : C H O ( s ) + 6 O ( g ) → 6 CO ( g ) + 6 H O (
l ) + heat ΔG = − 2880 kJ per mol of C H O The negative ΔG indicates that the reaction can occur spontaneously . The potential of NADH and FADH is converted to
more ATP through an electron transport chain with oxygen as the `` terminal electron acceptor '' . Most of the ATP produced by aerobic cellular respiration is
made by oxidative phosphorylation . This works by the energy released in the consumption of pyruvate being used to create a chemiosmotic potential by pumping
protons across a membrane . This potential is then used to drive ATP synthase and produce ATP from ADP and a phosphate group .
</item 20>
=== END ITEM id=f47d059c85c493fa ===

=== ITEM id=a3bd4f68e24eddde ===
Gold sentences and facts:
Sentence 0: In the light - dependent reactions ( mainly three vital reaction steps : ( I ) Hill and Bendall 's Z - scheme of cyclic and non-cyclic reactions , ( II ) Mitchell 's chemi - osmosis for ATP synthesis and ( III ) Dolai 's S - state diagrams in water - splitting ) , one molecule of the pigment chlorophyll absorbs one photon and loses one electron . This electron is passed to a modified form of chlorophyll called pheophytin , which passes the electron to a quinone molecule , starting the flow of electrons down an electron transport chain that leads to the ultimate reduction of NADP to NADPH . In addition , this creates a proton gradient ( energy gradient ) across the chloroplast membrane , which is used by ATP synthase in the synthesis of ATP . The chlorophyll molecule ultimately regains the electron it lost when a water molecule is split in a process called photolysis , which releases a dioxygen ( O ) molecule as a waste product .
  Fact 0.0: The light-dependent reactions have three vital reaction steps.
  Fact 0.1: Step I of the light-dependent reactions is Hill and Bendall's Z-scheme of cyclic and non-cyclic reactions.
  Fact 0.2: Step II of the light-dependent reactions is Mitchell's chemi-osmosis for ATP synthesis.
  Fact 0.3: Step III of the light-dependent reactions is Dolai's S-state diagrams in water-splitting.
  Fact 0.4: In the light-dependent reactions, one molecule of the pigment chlorophyll absorbs one photon.
  Fact 0.5: In the light-dependent reactions, one molecule of chlorophyll loses one electron.
  Fact 0.6: The lost electron is passed to a modified form of chlorophyll called pheophytin.
  Fact 0.7: Pheophytin passes the electron to a quinone molecule.
  Fact 0.8: This starts the flow of electrons down an electron transport chain.
  Fact 0.9: The electron transport chain leads to the ultimate reduction of NADP to NADPH.
  Fact 0.10: The electron flow creates a proton gradient (energy gradient) across the chloroplast membrane.
  Fact 0.11: ATP synthase uses the proton gradient in the synthesis of ATP.
  Fact 0.12: The chlorophyll molecule ultimately regains the electron it lost.
  Fact 0.13: The electron is regained when a water molecule is split in a process called photolysis.
  Fact 0.14: Photolysis releases a dioxygen (O) molecule as a waste product.
Sentence 1: Although photosynthesis is performed differently by different species , the process always begins when energy from light is absorbed by proteins called reaction centres that contain green chlorophyll pigments . In plants , these proteins are held inside organelles called chloroplasts , which are most abundant in leaf cells , while in bacteria they are embedded in the plasma membrane . In these light - dependent reactions , some energy is used to strip electrons from suitable substances , such as water , producing oxygen gas . The hydrogen freed by the splitting of water is used in the creation of two further compounds that act as an immediate energy storage means : reduced nicotinamide adenine dinucleotide phosphate ( NADPH ) and adenosine triphosphate ( ATP ) , the `` energy currency '' of cells .
  Fact 1.0: Photosynthesis is performed differently by different species.
  Fact 1.1: Photosynthesis always begins when energy from light is absorbed by proteins called reaction centres.
  Fact 1.2: Reaction centres are proteins that contain green chlorophyll pigments.
  Fact 1.3: In plants, reaction centres are held inside organelles called chloroplasts.
  Fact 1.4: Chloroplasts are most abundant in leaf cells.
  Fact 1.5: In bacteria, reaction centres are embedded in the plasma membrane.
  Fact 1.6: In the light-dependent reactions, some energy is used to strip electrons from suitable substances, such as water.
  Fact 1.7: The light-dependent reactions produce oxygen gas.
  Fact 1.8: The hydrogen freed by splitting water is used in the creation of two further compounds.
  Fact 1.9: The two compounds act as an immediate energy storage means.
  Fact 1.10: The two compounds are reduced nicotinamide adenine dinucleotide phosphate (NADPH) and adenosine triphosphate (ATP).
  Fact 1.11: ATP is the energy currency of cells.
Sentence 2: Photosynthesis occurs in two stages . In the first stage , light - dependent reactions or light reactions capture the energy of light and use it to make the energy - storage molecules ATP and NADPH . During the second stage , the light - independent reactions use these products to capture and reduce carbon dioxide .
  Fact 2.0: Photosynthesis occurs in two stages.
  Fact 2.1: In the first stage, light-dependent reactions (light reactions) capture the energy of light.
  Fact 2.2: In the first stage, the light-dependent reactions use the captured energy to make the energy-storage molecules ATP and NADPH.
  Fact 2.3: During the second stage, the light-independent reactions use ATP and NADPH.
  Fact 2.4: In the second stage, the light-independent reactions capture and reduce carbon dioxide.

Retrieved items:
<item 1>
Photosynthesis
Louis N.M. Duysens and Jan Amesz discovered that chlorophyll a will absorb one light , oxidize cytochrome f , chlorophyll a ( and other pigments ) will absorb
another light , but will reduce this same oxidized cytochrome , stating the two light reactions are in series . Development of the concept In 1893 , Charles
Reid Barnes proposed two terms , photosyntax and photosynthesis , for the biological process of synthesis of complex carbon compounds out of carbonic acid , in
the presence of chlorophyll , under the influence of light . Over time , the term photosynthesis came into common usage as the term of choice . Later discovery
of anoxygenic photosynthetic bacteria and photophosphorylation necessitated redefinition of the term . C3 : C4 photosynthesis Research After WWII at late 1940
at the University of California , Berkeley , the details of photosynthetic carbon metabolism were sorted out by the chemists Melvin Calvin , Andrew Benson ,
James Bassham and a score of students and researchers utilizing the carbon - 14 isotope and paper chromatography techniques .
</item 1>

<item 2>
Photosynthesis
Cornelis Van Niel made key discoveries explaining the chemistry of photosynthesis . By studying purple sulfur bacteria and green bacteria he was the first to
demonstrate that photosynthesis is a light - dependent redox reaction , in which hydrogen reduces carbon dioxide . Robert Emerson discovered two light reactions
by testing plant productivity using different wavelengths of light . With the red alone , the light reactions were suppressed . When blue and red were combined
, the output was much more substantial . Thus , there were two photosystems , one absorbing up to 600 nm wavelengths , the other up to 700 nm . The former is
known as PSII , the latter is PSI . PSI contains only chlorophyll `` a '' , PSII contains primarily chlorophyll `` a '' with most of the available chlorophyll
`` b '' , among other pigment . These include phycobilins , which are the red and blue pigments of red and blue algae respectively , and fucoxanthol for brown
algae and diatoms .
</item 2>

<item 3>
Photosynthesis
The process is most productive when the absorption of quanta are equal in both the PSII and PSI , assuring that input energy from the antenna complex is divided
between the PSI and PSII system , which in turn powers the photochemistry . Melvin Calvin works in his photosynthesis laboratory . Robert Hill thought that a
complex of reactions consisting of an intermediate to cytochrome b ( now a plastoquinone ) , another is from cytochrome f to a step in the carbohydrate -
generating mechanisms . These are linked by plastoquinone , which does require energy to reduce cytochrome f for it is a sufficient reductant . Further
experiments to prove that the oxygen developed during the photosynthesis of green plants came from water , were performed by Hill in 1937 and 1939 . He showed
that isolated chloroplasts give off oxygen in the presence of unnatural reducing agents like iron oxalate , ferricyanide or benzoquinone after exposure to light
. The Hill reaction is as follows : 2 H O + 2 A + ( light , chloroplasts ) → 2 AH + O where A is the electron acceptor .
</item 3>

<item 4>
Photosynthesis
The overall equation for the light - independent reactions in green plants is 3 CO + 9 ATP + 6 NADPH + 6 H → C H O - phosphate + 9 ADP + 8 P + 6 NADP + 3 H O
Overview of the Calvin cycle and carbon fixation Carbon fixation produces the intermediate three - carbon sugar product , which is then converted to the final
carbohydrate products . The simple carbon sugars produced by photosynthesis are then used in the forming of other organic compounds , such as the building
material cellulose , the precursors for lipid and amino acid biosynthesis , or as a fuel in cellular respiration . The latter occurs not only in plants but also
in animals when the energy from plants is passed through a food chain . The fixation or reduction of carbon dioxide is a process in which carbon dioxide
combines with a five - carbon sugar , ribulose 1 , 5 - bisphosphate , to yield two molecules of a three - carbon compound , glycerate 3 - phosphate , also known
as 3 - phosphoglycerate .
</item 4>

<item 5>
Photosynthesis
but canceling n water molecules from each side gives the net equation : CO + H O + photons → ( CH O ) + O carbon dioxide + water + light energy → carbohydrate +
oxygen Other processes substitute other compounds ( such as arsenite ) for water in the electron - supply role ; for example some microbes use sunlight to
oxidize arsenite to arsenate : The equation for this reaction is : CO + ( AsO 3 − 3 ) + photons → ( AsO 3 − 4 ) + CO carbon dioxide + arsenite + light energy →
arsenate + carbon monoxide ( used to build other compounds in subsequent reactions ) Photosynthesis occurs in two stages . In the first stage , light -
dependent reactions or light reactions capture the energy of light and use it to make the energy - storage molecules ATP and NADPH . During the second stage ,
the light - independent reactions use these products to capture and reduce carbon dioxide . Most organisms that utilize oxygenic photosynthesis use visible
light for the light - dependent reactions , although at least three use shortwave infrared or , more specifically , far - red radiation . Some organisms employ
even more radical variants of photosynthesis .
</item 5>

<item 6>
Photosynthesis
Contents ( hide ) 1 Overview 2 Photosynthetic membranes and organelles 3 Light - dependent reactions 3.1 Z scheme 3.2 Water photolysis 4 Light - independent
reactions 4.1 Calvin cycle 4.2 Carbon concentrating mechanisms 4.2. 1 On land 4.2. 2 In water 5 Order and kinetics 6 Efficiency 7 Evolution 7.1 Symbiosis and
the origin of chloroplasts 7.2 Cyanobacteria and the evolution of photosynthesis 8 Discovery 8.1 Development of the concept 8.2 C3 : C4 photosynthesis research
9 Factors 9.1 Light intensity ( irradiance ) , wavelength and temperature 9.2 Carbon dioxide levels and photorespiration 10 See also 11 References 12 Further
reading 12.1 Books 12.2 Papers 13 External links Overview Photosynthesis changes sunlight into chemical energy , splits water to liberate O , and fixes CO into
sugar . Photosynthetic organisms are photoautotrophs , which means that they are able to synthesize food directly from carbon dioxide and water using energy
from light .
</item 6>

<item 7>
Photosynthesis
Z scheme The `` Z scheme '' In plants , light - dependent reactions occur in the thylakoid membranes of the chloroplasts where they drive the synthesis of ATP
and NADPH . The light - dependent reactions are of two forms : cyclic and non-cyclic . In the non-cyclic reaction , the photons are captured in the light -
harvesting antenna complexes of photosystem II by chlorophyll and other accessory pigments ( see diagram at right ) . The absorption of a photon by the antenna
complex frees an electron by a process called photoinduced charge separation . The antenna system is at the core of the chlorophyll molecule of the photosystem
II reaction center . That freed electron is transferred to the primary electron - acceptor molecule , pheophytin . As the electrons are shuttled through an
electron transport chain ( the so - called Z - scheme shown in the diagram ) , it initially functions to generate a chemiosmotic potential by pumping proton
cations ( H ) across the membrane and into the thylakoid space .
</item 7>

<item 8>
Photosynthesis
The cyclic reaction takes place only at photosystem I. Once the electron is displaced from the photosystem , the electron is passed down the electron acceptor
molecules and returns to photosystem I , from where it was emitted , hence the name cyclic reaction . Water photolysis Main articles : Photodissociation and
Oxygen evolution The NADPH is the main reducing agent produced by chloroplasts , which then goes on to provide a source of energetic electrons in other cellular
reactions . Its production leaves chlorophyll in photosystem I with a deficit of electrons ( chlorophyll has been oxidized ) , which must be balanced by some
other reducing agent that will supply the missing electron . The excited electrons lost from chlorophyll from photosystem I are supplied from the electron
transport chain by plastocyanin . However , since photosystem II is the first step of the Z - scheme , an external source of electrons is required to reduce its
oxidized chlorophyll a molecules . The source of electrons in green - plant and cyanobacterial photosynthesis is water .
</item 8>

<item 9>
Photosynthesis
IOSR Journal of Pharmacy and Biological Sciences . 12 ( 6 ) : 65 - 67 . doi : 10.9790 / 3008 - 1206026567 . ISSN 2319 - 7676 . Photosystem II is the only known
biological enzyme that carries out this oxidation of water . The hydrogen ions released contribute to the transmembrane chemiosmotic potential that leads to ATP
synthesis . Oxygen is a waste product of light - dependent reactions , but the majority of organisms on Earth use oxygen for cellular respiration , including
photosynthetic organisms . Light - independent reactions Calvin cycle Main articles : Calvin cycle , Carbon fixation , and Light - independent reactions In the
light - independent ( or `` dark '' ) reactions , the enzyme RuBisCO captures CO from the atmosphere and , in a process called the Calvin - Benson cycle , it
uses the newly formed NADPH and releases three - carbon sugars , which are later combined to form sucrose and starch .
</item 9>

<item 10>
Photosynthesis
Light - dependent reactions Light - dependent reactions of photosynthesis at the thylakoid membrane Main article : Light - dependent reactions In the light -
dependent reactions ( mainly three vital reaction steps : ( I ) Hill and Bendall 's Z - scheme of cyclic and non-cyclic reactions , ( II ) Mitchell 's chemi -
osmosis for ATP synthesis and ( III ) Dolai 's S - state diagrams in water - splitting ) , one molecule of the pigment chlorophyll absorbs one photon and loses
one electron . This electron is passed to a modified form of chlorophyll called pheophytin , which passes the electron to a quinone molecule , starting the flow
of electrons down an electron transport chain that leads to the ultimate reduction of NADP to NADPH . In addition , this creates a proton gradient ( energy
gradient ) across the chloroplast membrane , which is used by ATP synthase in the synthesis of ATP . The chlorophyll molecule ultimately regains the electron it
lost when a water molecule is split in a process called photolysis , which releases a dioxygen ( O ) molecule as a waste product .
</item 10>
=== END ITEM id=a3bd4f68e24eddde ===
