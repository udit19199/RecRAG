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

=== ITEM id=8a2a41ec6bafe5f4 ===
Gold sentences and facts:
Sentence 0: The ability to compare ammunition is a direct result of the invention of rifling around the turn of the 16th century . By forcing the bullet to spin as it travels down the barrel of the weapon the bullet 's accuracy greatly increases . At the same time , the rifling leaves marks on the bullet that are indicative of that particular barrel . Prior to mass production of firearms , each barrel and bullet mold was hand made by gunsmiths making them unique . The first successful documented case of forensic firearm examination occurred in 1835 when a member of the Bow Street Runners in London matched a recovered bullet from a murder victim to a specific mold in a suspect 's home confirming that he made the bullet . Further evidence that the bullet maker was the perpetrator was found in his home and he was convicted . As manufacturing and automation replaced hand tools , the ability to compare bullets became impossible due to the standardization of molds within a specific company . However , experts in the field postulated that there were microscopic differences on each barrel left during the manufacturing process . These differences were a result of wear on the machines and since each new weapon caused a tiny amount of wear , each barrel would be slightly different from every other barrel produced by that company . Also , each bullet fired from a specific barrel would be printed with the same marks , allowing investigators to identify the weapon that fired a specific bullet .
  Fact 0.0: The ability to compare ammunition is a direct result of the invention of rifling.
  Fact 0.1: Rifling was invented around the turn of the 16th century.
  Fact 0.2: Rifling forces the bullet to spin as it travels down the barrel of the weapon.
  Fact 0.3: Rifling greatly increases the bullet's accuracy.
  Fact 0.4: At the same time, rifling leaves marks on the bullet that are indicative of that particular barrel.
  Fact 0.5: Before mass production of firearms, each barrel and bullet mold was hand made by gunsmiths, making each one unique.
  Fact 0.6: The first successful documented case of forensic firearm examination occurred in 1835.
  Fact 0.7: In that 1835 case, a member of the Bow Street Runners in London matched a recovered bullet from a murder victim to a specific mold in a suspect's home.
  Fact 0.8: In that 1835 case, the match confirmed that the suspect made the bullet.
  Fact 0.9: Further evidence that the bullet maker was the perpetrator was found in his home.
  Fact 0.10: The bullet maker was convicted.
  Fact 0.11: As manufacturing and automation replaced hand tools, the ability to compare bullets became impossible.
  Fact 0.12: The ability to compare bullets became impossible due to the standardization of molds within a specific company.
  Fact 0.13: Experts in the field postulated that there were microscopic differences on each barrel left during the manufacturing process.
  Fact 0.14: These differences resulted from wear on the machines.
  Fact 0.15: Since each new weapon caused a tiny amount of wear, each barrel would be slightly different from every other barrel produced by that company.
  Fact 0.16: Each bullet fired from a specific barrel would be printed with the same marks.
  Fact 0.17: The same marks allow investigators to identify the weapon that fired a specific bullet.

Retrieved items:
<item 1>
Stone Age
Retrieved 22 December 2016 . Jump up ^ Aczel , Amir D. ( 2000 ) . The Cave and the Cathedral : How a Real - Life Indiana Jones and a Research Scholar Decoded
the Ancient Art of Man . Hoboken : John Wiley & Sons Inc . pp. 157 -- 158 . Jump up ^ Martínez , Antonio Beltrán ( 1982 ) ( 1979 ) . Rock art of the Spanish
Levant . The Imprint of Man . Cambridge : Cambridge University Press . pp. 48 -- 51 . Jump up ^ Salvatore Piccolo , Ancient Stones ... , op . cit . References
Barham , Lawrence ; Mitchell , Peter ( 2008 ) . The First Africans : African Archaeology from the Earliest Toolmakers to Most Recent Foragers . Cambridge World
Archaeology . Oxford : Oxford University Press . Belmaker , Miriam ( March 2006 ) . Community Structure through Time : ' Ubeidiya , a Lower Pleistocene Site as
a Case Study ( Thesis ) ( PDF ) . Paleoanthropology Society .
</item 1>

<item 2>
Stone Age
Prior to the discovery of these `` Lomekwian '' tools , the oldest known stone tools had been found at several sites at Gona , Ethiopia , on the sediments of
the paleo - Awash River , which serve to date them . All the tools come from the Busidama Formation , which lies above a disconformity , or missing layer ,
which would have been from 2.9 to 2.7 mya . The oldest sites containing tools are dated to 2.6 -- 2.55 mya . One of the most striking circumstances about these
sites is that they are from the Late Pliocene , where previous to their discovery tools were thought to have evolved only in the Pleistocene . Excavators at the
locality point out that : `` ... the earliest stone tool makers were skilled flintknappers ... The possible reasons behind this seeming abrupt transition from
the absence of stone tools to the presence thereof include ... gaps in the geological record . '' The species who made the Pliocene tools remains unknown .
</item 2>

<item 3>
Stone Age
21 Jump up ^ Belmaker 2006 , p. 20 Jump up ^ `` Acheulian stone tools discovered near Chennai '' . The Hindu . Jump up ^ `` Bose , China '' . What Does It Mean
to be Human ? . Smithsonian National Museum of Natural History . Jump up ^ Dalton , Rex ( 2 September 2009 ) . `` Europe 's oldest axes discovered '' . Nature
News . Nature . doi : 10.1038 / news. 2009.878 . Jump up ^ Giovanni Muttoni ; et al. ( 2009 ) . `` Pleistocene magnetochronology of early hominid sites at
Ceprano and Fontana Ranuccio , Italy '' ( PDF ) . Earth and Planetary Science Letters. 286 : 255 -- 268 . Bibcode : 2009E&PSL. 286 ... 255M . doi : 10.1016 / j.
epsl. 2009.06. 032 . Jump up ^ Bowler , J.M. ; Johnston , H. ; Olley , J.M.
</item 3>

<item 4>
Stone Age
Its beginnings are roughly contemporaneous with the European Upper Paleolithic . It lasts until historical times and this includes cultures corresponding to
Mesolithic and Neolithic in other regions . Material culture Tools Stone tools were made from a variety of stones . For example , flint and chert were shaped (
or chipped ) for use as cutting tools and weapons , while basalt and sandstone were used for ground stone tools , such as quern - stones . Wood , bone , shell ,
antler ( deer ) and other materials were widely used , as well . During the most recent part of the period , sediments ( such as clay ) were used to make
pottery . Agriculture was developed and certain animals were domesticated as well . Some species of non-primates are able to use stone tools , such as the sea
otter , which breaks abalone shells with them . Primates can both use and manufacture stone tools . This combination of abilities is more marked in apes and men
, but only men , or more generally Hominans , depend on tool use for survival .
</item 4>

<item 5>
Stone Age
Similarly there is no evidence that the Mediterranean was passable at Gibraltar or anywhere else to H. erectus or earlier hominans . They might have reached
Italy and Spain along the coasts . In northern Europe pebble tools are found earliest at Happisburgh , United Kingdom , from 0.8 mya . The last traces are from
Kent 's Cavern , dated 0.5 mya . By that time H. erectus is regarded as having been extinct ; however , a more modern version apparently had evolved , Homo
heidelbergensis , who must have inherited the tools . He also explains the last of the Acheulean in Germany at 0.4 mya . In the late 19th and early 20th
centuries archaeologists worked on the assumptions that a succession of Hominans and cultures prevailed , that one replaced another .
</item 5>

<item 6>
Stone Age
The mystery would be elucidated by African archaeology at Olduvai , but meanwhile , in the early 20th century , the term `` Pre-Acheulean '' came into use in
climatology . C.E.P , Brooks , a British climatologist working in the United States , used the term to describe a `` chalky boulder clay '' underlying a layer
of gravel at Hoxne , central England , where Acheulean tools had been found . Whether any tools would be found in it and what type was not known . Hugo
Obermaier , a contemporary German archaeologist working in Spain , quipped : `` Unfortunately , the stage of human industry which corresponds to these deposits
can not be positively identified . All we can say is that it is pre-Acheulean ... '' This uncertainty was clarified by the subsequent excavations at Olduvai ;
nevertheless , the term is still in use for pre-Acheulean contexts , mainly across Eurasia , that are yet unspecified or uncertain but with the understanding
that they are or will turn out to be pebble - tool . There are ample associations of Mode 2 with H. erectus in Eurasia .
</item 6>

<item 7>
Stone Age
Towards the end of Oldowan in Africa a new species appeared over the range of Homo habilis : Homo erectus . The earliest `` unambiguous '' evidence is a whole
cranium , KNM - ER 3733 ( a find identifier ) from Koobi Fora in Kenya , dated to 1.78 mya . An early skull fragment , KNM - ER 2598 , dated to 1.9 mya , is
considered a good candidate also . Transitions in paleoanthropology are always hard to find , if not impossible , but based on the `` long - legged '' limb
morphology shared by H. habilis and H. rudolfensis in East Africa , an evolution from one of those two has been suggested . The most immediate cause of the new
adjustments appears to have been an increasing aridity in the region and consequent contraction of parkland savanna , interspersed with trees and groves , in
favor of open grassland , dated 1.8 -- 1.7 mya .
</item 7>

<item 8>
Stone Age
H. erectus is dated 1.8 -- 0.6 mya . According to this chronology Mode 1 was inherited by Homo from unknown Hominans , probably Australopithecus and
Paranthropus , who must have continued on with Mode 1 and then with Mode 2 until their extinction no later than 1.1 mya . Meanwhile , living contemporaneously
in the same regions H. habilis inherited the tools around 2.3 mya . At about 1.9 mya H. erectus came on stage and lived contemporaneously with the others . Mode
1 was now being shared by a number of Hominans over the same ranges , presumably subsisting in different niches , but the archaeology is not precise enough to
say which . Oldowan out of Africa Tools of the Oldowan tradition first came to archaeological attention in Europe , where , being intrusive and not well defined
, compared to the Acheulean , they were puzzling to archaeologists .
</item 8>

<item 9>
Stone Age
This is a Mode 1 , or Oldowan , stone tool from the western Sahara . Oldowan in Africa Main article : Oldowan The earliest documented stone tools have been
found in eastern Africa , manufacturers unknown , at the 3.3 million year old site of Lomekwi 3 in Kenya . Better known are the later tools belonging to an
industry known as Oldowan , after the type site of Olduvai Gorge in Tanzania . The tools were formed by knocking pieces off a river pebble , or stones like it ,
with a hammerstone to obtain large and small pieces with one or more sharp edges . The original stone is called a core ; the resultant pieces , flakes .
Typically , but not necessarily , small pieces are detached from a larger piece , in which case the larger piece may be called the core and the smaller pieces
the flakes . The prevalent usage , however , is to call all the results flakes , which can be confusing . A split in half is called bipolar flaking .
Consequently , the method is often called `` core - and - flake '' .
</item 9>

<item 10>
Stone Age
106 Jump up ^ Barham & Mitchell 2008 , p. 147 Jump up ^ BBC News , 21 / 05 / 2015 : Oldest stone tools pre-date earliest humans ^ Jump up to : Harmand , Sonia ;
et al. ( 21 May 2015 ) . `` 3.3 - million - year - old stone tools from Lomekwi 3 , West Turkana , Kenya '' . Nature . 521 : 310 -- 315 . PMID 25993961 . doi :
10.1038 / nature14464 . Jump up ^ Rogers & Semaw 2009 , pp. 162 -- 163 Jump up ^ Rogers & Semaw 2009 , p. 155 Jump up ^ As to whether aethiopicus is the genus
Australopithecus or the genus Paranthropus , broken out to include the more robust forms , anthropological opinion is divided and both usages occur in the
professional sources . Jump up ^ Rogers & Semaw 2009 , p. 164 Jump up ^ `` Neolithic Vinca was a metallurgical culture '' . Archaeo News . Reuters.
</item 10>

<item 11>
Stone Age
Globally , societies were hunter - gatherers but evidence of regional identities begins to appear in the wide variety of stone tool types being developed to
suit very different environments . Epipaleolithic / Mesolithic Main articles : Epipaleolithic and Mesolithic The period starting from the end of the last ice
age , 10,000 years ago , to around 6,000 years ago was characterized by rising sea levels and a need to adapt to a changing environment and find new food
sources . The development of Mode 5 ( microlith ) tools began in response to these changes . They were derived from the previous Paleolithic tools , hence the
term Epipaleolithic , or were intermediate between the Paleolithic and the Neolithic , hence the term Mesolithic ( Middle Stone Age ) . The choice of a word
depends on exact circumstances and the inclination of the archaeologists excavating the site . Microliths were used in the manufacture of more efficient
composite tools , resulting in an intensification of hunting and fishing and with increasing social activity the development of more complex settlements , such
as Lepenski Vir . Domestication of the dog as a hunting companion probably dates to this period .
</item 11>

<item 12>
Stone Age
There is additional evidence that Oldowan , or Mode 1 , tools were utilized in `` percussion technology '' ; that is , they were designed to be gripped at the
blunt end and strike something with the edge , from which use they were given the name of choppers . Modern science has been able to detect mammalian blood
cells on Mode 1 tools at Sterkfontein , Member 5 East , in South Africa . As the blood must have come from a fresh kill , the tool users are likely to have done
the killing and used the tools for butchering . Plant residues bonded to the silicon of some tools confirm the use to chop plants . Although the exact species
authoring the tools remains unknown , Mode 1 tools in Africa were manufactured and used predominantly by Homo habilis . They can not be said to have developed
these tools or to have contributed the tradition to technology . They continued a tradition of yet unknown origin . As chimpanzees sometimes naturally use
percussion to extract or prepare food in the wild , and may use either unmodified stones or stones that they have split , creating an Oldowan tool , the
tradition may well be far older than its current record .
</item 12>

<item 13>
Stone Age
Some Oldowan tools are more carefully prepared to form a more regular edge . One distinguishing criterion is the size of the flakes . In contrast to the Oldowan
`` small flake '' tradition , Acheulean is `` large flake : '' `` The primary technological distinction remaining between Oldowan and the Acheulean is the
preference for large flakes ( > 10 cm ) as blanks for making large cutting tools ( handaxes and cleavers ) in the Acheulean . '' `` Large Cutting Tool ( LCT )
'' has become part of the standard terminology as well . In North Africa , the presence of Mode 2 remains a mystery , as the oldest finds are from Thomas Quarry
in Morocco at 0.9 mya . Archaeological attention , however , shifts to the Jordan Rift Valley , an extension of the East African Rift Valley ( the east bank of
the Jordan is slowly sliding northward as East Africa is thrust away from Africa ) . Evidence of use of the Nile Valley is in deficit , but Hominans could
easily have reached the palaeo - Jordan river from Ethiopia along the shores of the Red Sea , one side or the other .
</item 13>

<item 14>
Stone Age
Mode 2 is often found in association with H. erectus . It makes sense that the most advanced tools should have been innovated by the most advanced Hominan ;
consequently , they are typically given credit for the innovation . A Mode 2 tool is a biface consisting of two concave surfaces intersecting to form a cutting
edge all the way around , except in the case of tools intended to feature a point . More work and planning go into the manufacture of a Mode 2 tool . The
manufacturer hits a slab off a larger rock to use as a blank . Then large flakes are struck off the blank and worked into bifaces by hard - hammer percussion on
an anvil stone . Finally the edge is retouched : small flakes are hit off with a bone or wood soft hammer to sharpen or resharpen it . The core can be either
the blank or another flake . Blanks are ported for manufacturing supply in places where nature has provided no suitable stone . Although most Mode 2 tools are
easily distinguished from Mode 1 , there is a close similarity of some Oldowan and some Acheulean , which can lead to confusion .
</item 14>

<item 15>
Stone Age
It is dated 1.53 -- 1.27 mya . The date of the tools therefore probably does not exceed 1.5 mya ; 1.4 is often given as a date . This chronology , which is
definitely later than in Kenya , supports the `` out of Africa '' hypothesis for Acheulean , if not for the Hominans . A Biface ( trihedral ) from Amar Merdeg
at Zagros foothill , Ilam , National Museum of Iran From Southwest Asia , as the Levant is now called , the Acheulean extended itself more slowly eastward ,
arriving at Isampur , India , about 1.2 mya . It does not appear in China and Korea until after 1mya and not at all in Indonesia . There is a discernible
boundary marking the furthest extent of the Acheulean eastward before 1 mya , called the Movius Line , after its proposer , Hallam L. Movius . On the east side
of the line the small flake tradition continues , but the tools are additionally worked Mode 1 , with flaking down the sides .
</item 15>

<item 16>
Stone Age
- stone Storage pit Hunting Arrow Boomerang throwing stick Bow and arrow history Nets Spear Spear - thrower baton harpoon woomera Schöningen Spears Projectile
points Arrowhead Bare Island Cascade Clovis Cresswell Cumberland Eden Folsom Lamoka Manis Site Plano Transverse arrowhead Systems Game drive system Buffalo jump
Toolmaking Earliest toolmaking Oldowan Acheulean Mousterian Clovis culture Cupstone Fire hardening Gravettian culture Hafting Hand axe Grooves Langdale axe
industry Levallois technique Lithic core Lithic reduction analysis debitage flake Lithic technology Magdalenian culture Metallurgy Microblade technology Mining
Prepared - core technique Solutrean industry Striking platform Tool stone Uniface Yubetsu technique Other tools Adze Awl bone Axe Bannerstone Blade prismatic
Bone tool Bow drill Burin Canoe Oar Pesse canoe Chopper tool Cleaver Denticulate tool Fire plough Fire - saw Hammerstone Knife Microlith Quern - stone Racloir
Rope Scraper side Stone tool Tally stick Weapons Wheel illustration Architecture Ceremonial Göbekli Tepe Kiva Standing stones megalith row Stonehenge Pyramid
Dwellings Neolithic architecture British
</item 16>

<item 17>
Stone Age
Today the presence of multiple hominans living contemporaneously near each other for long periods is accepted as proved true ; moreover , by the time the
previously assumed `` earliest '' culture arrived in northern Europe , the rest of Africa and Eurasia had progressed to the Middle and Upper Palaeolithic , so
that across the earth all three were for a time contemporaneous . In any given region there was a progression from Oldowan to Acheulean , Lower to Upper , no
doubt . Acheulean in Africa Main article : Acheulean An Acheulean tool , not worked over the entire surface The end of Oldowan in Africa was brought on by the
appearance of Acheulean , or Mode 2 , stone tools . The earliest known instances are in the 1.7 -- 1.6 mya layer at Kokiselei , West Turkana , Kenya . At
Sterkfontein , South Africa , they are in Member 5 West , 1.7 -- 1.4 mya . The 1.7 is a fairly certain , fairly standard date . Mode 2 is often found in
association with H. erectus .
</item 17>

<item 18>
Stone Age
Starting in the grasslands of the rift , Homo erectus , the predecessor of modern humans , found an ecological niche as a tool - maker and developed a
dependence on it , becoming a `` tool equipped savanna dweller . '' Stone Age in archaeology Beginning of the Stone Age Obsidian projectile point The oldest
indirect evidence found of stone tool use is fossilised animal bones with tool marks ; these are 3.4 million years old and were found in the Lower Awash Valley
in Ethiopia . Archaeological discoveries in Kenya in 2015 , identifying possibly the oldest known evidence of hominin use of tools to date , have indicated that
Kenyanthropus platyops ( a 3.2 to 3.5 - million - year - old Pliocene hominin fossil discovered in Lake Turkana , Kenya in 1999 ) may have been the earliest
tool - users known . The oldest stone tools were excavated from the site of Lomekwi 3 in West Turkana , northwestern Kenya , and date to 3.3 million years old .
</item 18>

<item 19>
Stone Age
There are ample associations of Mode 2 with H. erectus in Eurasia . H. erectus -- Mode 1 associations are scantier but they do exist , especially in the Far
East . One strong piece of evidence prevents the conclusion that only H. erectus reached Eurasia : at Yiron , Israel , Mode 1 tools have been found dating to
2.4 mya , about 0.5 my earlier than the known H. erectus finds . If the date is correct , either another Hominan preceded H. erectus out of Africa or the
earliest H. erectus has yet to be found . After the initial appearance at Gona in Ethiopia at 2.7 mya , pebble tools date from 2.0 mya at Sterkfontein , Member
5 , South Africa , and from 1.8 mya at El Kherba , Algeria , North Africa . The manufacturers had already left pebble tools at Yiron , Israel , at 2.4 mya ,
Riwat , Pakistan , at 2.0 mya , and Renzidong , South China , at over 2 mya .
</item 19>

<item 20>
Stone Age
About 700,000 years ago , a new Lower Paleolithic tool , the hand ax , appeared . The earliest European hand axes are assigned to the Abbevillian industry ,
which developed in northern France in the valley of the Somme River ; a later , more refined hand - ax tradition is seen in the Acheulian industry , evidence of
which has been found in Europe , Africa , the Middle East , and Asia . Some of the earliest known hand axes were found at Olduvai Gorge ( Tanzania ) in
association with remains of H. erectus . Alongside the hand - axe tradition there developed a distinct and very different stone - tool industry , based on
flakes of stone : special tools were made from worked ( carefully shaped ) flakes of flint . In Europe , the Clactonian industry is one example of a flake
tradition . The early flake industries probably contributed to the development of the Middle Paleolithic flake tools of the Mousterian industry , which is
associated with the remains of Neanderthal man . This is a Mode 1 , or Oldowan , stone tool from the western Sahara .
</item 20>
=== END ITEM id=8a2a41ec6bafe5f4 ===

=== ITEM id=370025e3b71e4ecc ===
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
Samantha Cristoforetti
Samantha Cristoforetti (] ; born 26 April 1977 in Milan) is an Italian European Space Agency astronaut, Italian Air Force pilot and engineer.

 She holds the record for the longest uninterrupted spaceflight of a European astronaut (199 days, 16 hours), and until June 2017 held the record for the
longest single space flight by a woman until this was broken by Peggy Whitson.

 She is also the first Italian woman in space.

 Samantha Cristoforetti is also known as the first person who brewed an espresso coffee in space.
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
Philippe Perrin
Philippe Perrin (Colonel, French Air Force) (born January 6, 1963) is a French test pilot and former CNES and European Space Agency astronaut.
</item 3>

<item 4>
Sigmund Jähn
Sigmund Werner Paul Jähn (born 13 February 1937) is a German cosmonaut and pilot, who in 1978 became the first East German (and German native) to fly in space
as part of the Soviet Union's Interkosmos programme.
</item 4>

<item 5>
Marie-Josée Lord
Marie-Josée Lord is a Haitian-born Canadian soprano.

 Lord was adopted from Haiti at the age of six and grew up in Lévis.

 She made her professional debut as Liù in Turandot in 2003 at the Opéra de Québec.

 She was particularly noted for her Suor Angelica in 2006.

 Her debut album of arias was released in 2011, becoming one of the Canadian label Atma's best-selling recordings.
</item 5>

<item 6>
Jean-Loup Chrétien
Jean-Loup Jacques Marie Chrétien (born 20 August 1938) is a French retired "Général de Brigade" (brigadier general) in the "Armée de l'Air" (French air force),
and a former CNES spationaut.

 He flew on two Franco-Soviet space missions and a NASA Space Shuttle mission.

 Chrétien was the first Frenchman and the first western European in space.
</item 6>

<item 7>
Guylaine Maroist
Guylaine Maroist is a Canadian journalist, filmmaker, musician, scriptwriter and film director.

 She is well known for her documentary productions such as "Gentilly or Not To Be", "Time Bombs", "The Disunited States of Canada", and "God Save Justin
Trudeau".

 In 2011 she received the Governor General’s History Award for Popular History (The Pierre Berton Award) for her TV documentary series "J’ai la mémoire qui
tourne" ("My Memories On a Roll").

 She is President of Productions de la Ruelle, a documentary film production company in Montreal, and President of Les Artistes pour la Paix, a Quebec NGO
advocating peace and nuclear disarmament.
</item 7>

<item 8>
Annie Belle
Annie Brilland (born 10 December 1956) is a French actress and social worker.

 Her acting career began in 1974 and throughout the seventies, has had a series of varied roles in both French and Italian cinema, working with such directors
as Jean Rollin, Ruggero Deodato and Joe D'Amato.
</item 8>

<item 9>
Jean-Loup Puget
Jean-Loup Puget (born 7 March 1947) is a French astrophysicist.

 His current research interests lie in the Cosmic Microwave Background.

 Jean-Loup Puget and his collaborators reported the first identification of the Cosmic infrared background using COBE data.

 He is also, along with Alain Léger, credited with the origin of the hypothesis that the series of infrared lines observed in numerous astrophysical objects are
caused by emission from polycyclic aromatic hydrocarbons.

 He is currently principal investigator of the HFI module of the Planck space mission.
</item 9>

<item 10>
Claude Nicollier
Claude Nicollier (born 2 September 1944 in Vevey, Switzerland) is the first astronaut from Switzerland.

 He has flown on four Space Shuttle missions.

 His first spaceflight (STS-46) was in 1992, and his final spaceflight (STS-103) was in 1999.

 He took part in two servicing missions to the Hubble Space Telescope (called STS-61 and STS-103).

 During his final spaceflight he participated in a spacewalk, becoming the first European Space Agency astronaut to do so during a Space Shuttle mission
(previous ESA astronauts conducted spacewalks aboard "Mir", see List of spacewalks and moonwalks 1965–1999).

 In 2000 he was assigned to the Astronaut Office Extravehicular Activity Branch, while maintaining a position as Lead ESA Astronaut in Houston.

 Nicollier retired from ESA in April 2007.
</item 10>

<item 11>
Anne Tran
Anne Tran (born 27 April 1996) is a French female badminton player.

 In 2013, she won French National Badminton Championships in women's doubles event with her partner Delphine Lansac.

 In the same year, she won silver medal at the European Junior Badminton Championships in mixed team event, then in 2015 she won silver medal in girls' doubles
and bronze medal in mixed doubles events.
</item 11>

<item 12>
John Christiansen
John “Chris” Christiansen (May 1, 1923 － September 12, 1998) was the chief military test pilot for Lockheed California Company for over 30 years.

 He might be most known for having performed Lockheed S-3 Viking's maiden flight on January 21, 1972.

 His assignments also included the initial test flights of Lockheed P-3 Orion.

 Christiansen was born in Oslo, Norway in 1923 and became an American citizen in 1939.

 He later served in the U.S. Navy during World War II and the Korean Conflict.

 He began experimental flying for Lockheed Martin in 1953, and worked there until his retirement in 1984.

 He was a fellow at Society of Experimental Test Pilots.
</item 12>

<item 13>
Jean-François Clervoy
Jean-François André Clervoy (born 19 November 1958) is a French engineer and a CNES and ESA astronaut.

 He is a veteran of three NASA Space Shuttle missions.
</item 13>

<item 14>
Patrick Baudry
Patrick Pierre Roger Baudry (born March 6, 1946 in Cameroon), is a retired Lieutenant Colonel in the French Air Force and a former CNES astronaut.

 In 1985, he became the second French citizen in space, after Jean-Loup Chrétien, when he flew aboard NASA's Space Shuttle mission STS-51-G.
</item 14>

<item 15>
Christer Fuglesang
Arne Christer Fuglesang (] ) (born March 18, 1957 in Stockholm) is a Swedish physicist and an ESA astronaut.

 He was first launched aboard the STS-116 Space Shuttle mission on December 10, 2006, at 01:47 GMT, making him the first Swedish citizen in space.
</item 15>

<item 16>
Louisa Adams
Louisa Catherine Johnson Adams (February 12, 1775 – May 15, 1852), wife of John Quincy Adams, was First Lady of the United States from 1825 to 1829.

 The daughter of the American Consul in London, she was the first First Lady to be born outside the United States, or outside areas that were later to become
part of the United States, such as the Thirteen Colonies – a distinction that would not be replicated until 192 years later by Melania Trump.
</item 16>

<item 17>
Ulf Merbold
Dr. Ulf Dietrich Merbold (born June 20, 1941) is the first West German citizen and second German native (after Sigmund Jähn) to have flown in space.

 He is also the first member of the European Space Agency Astronaut Corps to participate in a spaceflight mission and the first non-US citizen to reach orbit in
a US spacecraft.

 In 1983, he and Byron Lichtenberg became the first Payload Specialists to fly on the shuttle.
</item 17>

<item 18>
Soyuz T-6
Soyuz T-6 was a manned spaceflight to Earth orbit to the Salyut 7 space station in 1982.

 Along with two Soviet cosmonauts, the crew included a Frenchman, Jean-Loup Chrétien.
</item 18>

<item 19>
ISSpresso
ISSpresso is the first espresso coffee machine designed for use in space, produced for the International Space Station by Argotec and Lavazza in a
public-private partnership with the Italian Space Agency (ASI).

 The first espresso coffee was drunk in space by astronaut Samantha Cristoforetti on 3 May 2015.

 ISSpresso is one of nine experiments selected by the Italian Space Agency for the Futura mission.
</item 19>

<item 20>
Soyuz TM-7
Soyuz TM-7 was the seventh manned spacecraft to dock with the Soviet Space Station Mir.

 Its launch in November 1988 represented the start of the fourth long duration expedition, Mir EO-4, as it carried two more Soviet cosmonauts, Sergei Krikalyov
and Alexander Volkov, to the station.

 They would join the third crew member of EO-4, cosmonaut/physician Valeri Polyakov, who was on Mir for the second half of EO-3.

 Also launched by Soyuz TM-7 was French astronaut Jean-Loup Chrétien, who would take part in the 24-day French mission known as Mir Aragatz.

 The spacecraft Soyuz TM-7 remained docked to Mir for the duration of EO-4.

 At the end of EO-4 in April 1989, due to delays in the launch schedule, Mir was left unmanned, and all three EO-4 crew members were transported back to Earth.
</item 20>
=== END ITEM id=370025e3b71e4ecc ===

=== ITEM id=d3c250fd67069e0c ===
Gold sentences and facts:
Sentence 0:  The body that was to become the Gran i General Consell was founded in 1249, and the Consell was abolished on 22 July 1718 by Philip V, empowered by the Nova Planta Decree of Majorca and Ibiza (28 November 1715).
  Fact 0.0: The body that was to become the Gran i General Consell was founded in 1249.
  Fact 0.1: The Consell was abolished on 22 July 1718.
  Fact 0.2: The Consell was abolished by Philip V.
  Fact 0.3: Philip V was empowered by the Nova Planta Decree of Majorca and Ibiza.
  Fact 0.4: The Nova Planta Decree of Majorca and Ibiza is dated 28 November 1715.
Sentence 1: Philip V (Spanish: "Felipe V" , French: "Philippe" , Italian: "Filippo" ; 19 December 1683 – 9 July 1746) was King of Spain from 1 November 1700 to 15 January 1724, when he abdicated in favour of his son Louis, and from 6 September 1724, when he reassumed the throne upon his son's death, to his own death 9 July 1746.
  Fact 1.0: Philip V's Spanish name is Felipe V.
  Fact 1.1: Philip V's French name is Philippe.
  Fact 1.2: Philip V's Italian name is Filippo.
  Fact 1.3: Philip V was born on 19 December 1683.
  Fact 1.4: Philip V died on 9 July 1746.
  Fact 1.5: Philip V was King of Spain from 1 November 1700 to 15 January 1724.
  Fact 1.6: Philip V abdicated in favour of his son Louis on 15 January 1724.
  Fact 1.7: Philip V reassumed the Spanish throne on 6 September 1724, upon his son's death.
  Fact 1.8: Philip V was King of Spain from 6 September 1724 until his death on 9 July 1746.

Retrieved items:
<item 1>
Duke of Bedford
Duke of Bedford (named after Bedford, England) is a title that has been created six times (for five distinct people) in the Peerage of England.

 The first and second creations came in 1414 in favour of Henry IV's third son, John, who later served as regent of France.

 He was made Earl of Kendal at the same time and was made Earl of Richmond later the same year.

 The titles became extinct on his death in 1435.

 The third creation came in 1470 in favour of George Neville, nephew of Warwick the Kingmaker.

 He was deprived of the title by Act of Parliament in 1478.

 The fourth creation came 1478 in favour of George, the third son of Edward IV.

 He died the following year at the age of two.

 The fifth creation came in 1485 in favour of Jasper Tudor, half-brother of Henry VI and uncle of Henry VII.

 He had already been created Earl of Pembroke in 1452.

 However, as he was a Lancastrian, his title was forfeited between 1461 and 1485 during the predominance of the House of York.
</item 1>

<item 2>
Edmund Mortimer, 5th Earl of March
Edmund de Mortimer, 5th Earl of March and 7th Earl of Ulster (6 November 1391 – 18 January 1425) was an English nobleman.

 A great-great-grandson of King Edward III of England, he was heir presumptive to King Richard II of England, his first cousin twice removed, when Richard II
was deposed in favour of Henry IV.

 Edmund Mortimer's claim to the throne was the basis of rebellions and plots against Henry IV and his son Henry V, and was later taken up by the House of York
in the Wars of the Roses, though Mortimer himself was an important and loyal vassal of Henry V and Henry VI.

 Edmund Mortimer was the last Earl of March of the Mortimer family.
</item 2>

<item 3>
Gheorghe Tătărescu
During his first time in office, he moved closer to King Carol II, leading an ambivalent policy toward the fascist Iron Guard and ultimately becoming
instrumental in establishing the authoritarian and corporatist regime around the National Renaissance Front.

 In 1940, he accepted the cession of Bessarabia and Northern Bukovina to the Soviet Union, and consequently had to resign.
</item 3>

<item 4>
Philip V of Spain
Philip V (Spanish: "Felipe V" , French: "Philippe" , Italian: "Filippo" ; 19 December 1683 – 9 July 1746) was King of Spain from 1 November 1700 to 15 January
1724, when he abdicated in favour of his son Louis, and from 6 September 1724, when he reassumed the throne upon his son's death, to his own death 9 July 1746.
</item 4>

<item 5>
Christopher I of Denmark
Christopher I (Danish: "Christoffer I" ) (1219 – 29 May 1259) was King of Denmark between 1252 and 1259.

 He was the son of Valdemar II of Denmark by his wife, Infanta Berengária of Portugal.

 He succeeded his brothers Eric IV Plovpenning and Abel of Denmark on the throne.

 Christopher was elected King upon the death of his older brother Abel in the summer of 1252.

 He was crowned at Lund Cathedral on Christmas Day 1252.
</item 5>

<item 6>
Ernest Augustus, King of Hanover
Ernest Augustus (5 June 1771 – 18 November 1851) was King of Hanover from 20 June 1837 until his death.

 He was the fifth son and eighth child of King George III of the United Kingdom and Hanover.

 As a fifth son, Ernest seemed unlikely to become a monarch, but none of his four elder brothers had a legitimate son who survived infancy.

 The Salic Law, which barred succession to or through a female, prevailed in Hanover; therefore, when his elder brother King William IV died in 1837, Ernest
succeeded him as King of Hanover.

 In the United Kingdom the succession to the monarchy was determined by primogeniture and his niece Victoria succeeded to the throne, thus ending the personal
union between the British Isles and Hanover that had existed since 1714.
</item 6>

<item 7>
Duke of Bedford
He regained the earldom in 1485 when his nephew Henry VII came to the throne and was elevated to the dukedom the same year.

 He had no legitimate children and the titles became extinct on his death in 1495.
</item 7>

<item 8>
Constance, Queen of Sicily
Constance (2 November 1154 – 27 November 1198) was Queen regnant of Sicily in 1194–98, jointly with her spouse from 1194 to 1197, and with her infant son
Frederick II, Holy Roman Emperor, in 1198, as the heiress of the Norman kings of Sicily.

 She was also Holy Roman Empress by marriage to Henry VI, Holy Roman Emperor.
</item 8>

<item 9>
Eric IV of Denmark
Eric IV, also known as Eric Ploughpenny or Eric Plowpenny (Danish: "Erik Plovpenning" ), (  1216 – 10 August 1250) was king of Denmark from 1241 until his death
in 1250.

 He was the son of King Valdemar II by his wife, Berengaria of Portugal, and brother of King Abel and King Christopher I.
</item 9>

<item 10>
John Biddle (Unitarian)
John Biddle or Bidle (born Wotton-under-Edge, Gloucestershire, England, 14 January 1615 – died 22 September 1662) was an influential English nontrinitarian, and
Unitarian.

 He is often called "the Father of English Unitarianism".
</item 10>

<item 11>
Line of succession to the former Romanian throne
The succession order to the throne of the Romanian monarchy, abolished since 1947, was regulated by the monarchical constitution of 1923 and the 1884 Law of the
Romanian Royal House Rules enacted pursuant to the 1866 Constitution of Romania which had confirmed the enthronement of Prince Karl (Carol) of
Hohenzollern-Sigmaringen.

 The defunct 1923 Constitution stipulated Salic law, according to which the throne was hereditary in King Carol I's legitimate descent and, if his male issue
failed, in the descent of his brothers of the Sigmaringen princely branch of the House of Hohenzollern, according to agnatic primogeniture and to the perpetual
exclusion of females and their descendants.

 The last monarch to reign in Romania was King Michael I, who was born in 1921, abdicated his throne on 30 December 1947 under coercion, and went into exile in
Switzerland.
</item 11>

<item 12>
Dum Diversas
Dum Diversas (English: "Until different") is a papal bull issued on 18 June 1452 by Pope Nicholas V.

 It authorized Afonso V of Portugal to conquer Saracens and pagans and consign them to "perpetual servitude".

 Pope Calixtus III reiterated the bull in 1456 with "Inter Caetera" (not to be confused with Alexander VI's), renewed by Pope Sixtus IV in 1481 and Pope Leo X
in 1514 with "Precelse denotionis".

 The concept of the consignment of exclusive spheres of influence to certain nation states was extended to the Americas in 1493 by Pope Alexander VI with "Inter
caetera".
</item 12>

<item 13>
Succession to the British throne
Succession to the British throne is determined by descent, gender (for people born before October 2011), legitimacy, and religion.

 Under common law, the Crown is inherited by a sovereign's children or by a childless sovereign's nearest collateral line.

 The Bill of Rights 1689 and the Act of Settlement 1701, restrict succession to the throne to the legitimate Protestant descendants of Sophia of Hanover that
are in "communion with the Church of England".

 Spouses of Roman Catholics were disqualified from 1689 until the law was amended in 2015.

 Protestant descendants of those excluded for being Roman Catholics are eligible.
</item 13>

<item 14>
House of Hanover
The House of Hanover (or the Hanoverians ; German: "Haus Hannover" ) is a German royal dynasty that ruled the Electorate and then the Kingdom of Hanover, and
that also provided monarchs of Great Britain and Ireland from 1714 and ruled the United Kingdom until the death of Queen Victoria in 1901.

 Upon Victoria's death, the British throne passed to her eldest son Edward VII, a member of the House of Saxe-Coburg and Gotha through his father.
</item 14>

<item 15>
Gran i General Consell
The Gran i General Consell (Catalan: "Great and General Council") was the supreme political, administrative, and representative organ of the Kingdom of Majorca.

 Since the Kingdom of Majorca did not have courts, the Gran i General Consell took over most of the functions they would otherwise have had, including the role
of a representative body.

 The Gran i General Consell evolved from the Catalan municipal councils, especially that of the City of Majorca (present-day Palma de Mallorca.

 The body that was to become the Gran i General Consell was founded in 1249, and the Consell was abolished on 22 July 1718 by Philip V, empowered by the Nova
Planta Decree of Majorca and Ibiza (28 November 1715).

 At the same time, all other separate Majorcan institutions were dissolved.
</item 15>

<item 16>
Alessandro Scarlatti
Pietro Alessandro Gaspare Scarlatti (2 May 1660 – 22 October 1725) was an Italian Baroque composer, especially famous for his operas and chamber cantatas.

 He is considered the founder of the Neapolitan school of opera.

 He was the father of two other composers, Domenico Scarlatti and Pietro Filippo Scarlatti.
</item 16>

<item 17>
Levan of Imereti
Levan (Georgian: ლევანი ) (1573–1590), of the Bagrationi Dynasty, was a king of Imereti from 1585 to 1588.

 He succeeded on the death of his father, George II, in 1585 when he was twelve years old.

 With his ascend to the throne, Leon faced a revolt by his own uncle, Constantine, who defied the royal authority and took control of Upper Imereti.

 Leon made an alliance with the Mingrelian prince Mamia IV Dadiani, married his sister Marekhi, and forced Constantine to surrender in 1587.

 A year later, Imereti was invaded by Simon I, the resurgent king of Kartli in eastern Georgia, who sought to reunify all Georgian lands under his crown.

 Leon was forced to flee to the highland province of Lechkhumi, but was soon able to resume the throne after Simon had to return to Kartli.
</item 17>

<item 18>
Pedro Luis de Borja Lanzol de Romaní
Pedro Luis de Borja Lanzol de Romaní, O.S.Io.Hieros.

 (1472–1511) was a Roman Catholic cardinal and cardinal-nephew and papal military leader.

 He received a wide variety of sinecures during the papacy of his great-uncle, Pope Alexander VI, but was exiled to Naples on the election of Borja rival Pope
Julius II.

 Borja also fought with the Knights Hospitaller in Jerusalem and Rhodes.
</item 18>

<item 19>
Eric III of Denmark
Eric III Lamb (Danish: "Erik III Lam" ) (  1120 – 27 August 1146) was the King of Denmark from 1137 until 1146.

 He was the grandson of Eric I of Denmark and the nephew of Eric II of Denmark, whom he succeeded on the throne.

 He abdicated in 1146, as the first and only Danish monarch to do so.

 His succession led to a period of civil war between Sweyn III, Canute V, and Valdemar I.
</item 19>

<item 20>
List of universities in Venezuela
Venezuela has a wide array of universities, offering courses in a broad variety of subjects, spread between a total 23 public and 24 private universities
located across several states.

 As a result of a Royal Decree signed by Philip V of Spain, the Central University of Venezuela—the country's oldest—was founded in 1721 as "Universidad Real y
Pontificia de Caracas".

 The campus was originally at the now-known "Palacio de las Academias" but, in 1944, president Isaías Medina Angarita relocated it to the University City of
Caracas.
</item 20>
=== END ITEM id=d3c250fd67069e0c ===

=== ITEM id=eaf8894426450114 ===
Gold sentences and facts:
Sentence 0: The Great Gatsby is a 1925 novel written by American author F. Scott Fitzgerald that follows a cast of characters living in the fictional town of West Egg on prosperous Long Island in the summer of 1922 . The story primarily concerns the young and mysterious millionaire Jay Gatsby and his quixotic passion and obsession for the beautiful former debutante Daisy Buchanan . Considered to be Fitzgerald 's magnum opus , The Great Gatsby explores themes of decadence , idealism , resistance to change , social upheaval , and excess , creating a portrait of the Jazz Age or the Roaring Twenties that has been described as a cautionary tale regarding the American Dream .
  Fact 0.0: The Great Gatsby is a 1925 novel.
  Fact 0.1: The Great Gatsby was written by American author F. Scott Fitzgerald.
  Fact 0.2: The Great Gatsby follows a cast of characters living in the fictional town of West Egg on prosperous Long Island in the summer of 1922.
  Fact 0.3: The fictional town of West Egg is on prosperous Long Island.
  Fact 0.4: The story of The Great Gatsby primarily concerns the young and mysterious millionaire Jay Gatsby.
  Fact 0.5: The story of The Great Gatsby concerns Jay Gatsby's quixotic passion and obsession for the beautiful former debutante Daisy Buchanan.
  Fact 0.6: Daisy Buchanan is a beautiful former debutante.
  Fact 0.7: The Great Gatsby is considered to be Fitzgerald's magnum opus.
  Fact 0.8: The Great Gatsby explores themes of decadence, idealism, resistance to change, social upheaval, and excess.
  Fact 0.9: The Great Gatsby creates a portrait of the Jazz Age, also called the Roaring Twenties.
  Fact 0.10: The Great Gatsby has been described as a cautionary tale regarding the American Dream.
Sentence 1: Set on the prosperous Long Island of 1922 , The Great Gatsby provides a critical social history of America during the Roaring Twenties within its fictional narrative . That era , known for unprecedented economic prosperity , the evolution of jazz music flapper culture , new technologies in communication ( motion pictures , broadcast radio , recorded music ) forging a genuine mass culture ; and bootlegging , along with other criminal activity , is plausibly depicted in Fitzgerald 's novel . Fitzgerald uses many of these societal developments of the 1920s that were to build Gatsby 's stories from many of the simple details like automobiles to broader themes like Fitzgerald 's discreet allusions to the organized crime culture which was the source of Gatsby 's fortune . Fitzgerald depicts the garish society of the Roaring Twenties by placing the book 's plotline within the historical context of the era .
  Fact 1.0: The Great Gatsby is set on the prosperous Long Island of 1922.
  Fact 1.1: The Great Gatsby provides a critical social history of America during the Roaring Twenties within its fictional narrative.
  Fact 1.2: The Roaring Twenties era was known for unprecedented economic prosperity.
  Fact 1.3: The Roaring Twenties era was known for the evolution of jazz music and flapper culture.
  Fact 1.4: The Roaring Twenties era saw new technologies in communication: motion pictures, broadcast radio, and recorded music.
  Fact 1.5: The new communication technologies of the Roaring Twenties forged a genuine mass culture.
  Fact 1.6: The Roaring Twenties era saw bootlegging, along with other criminal activity.
  Fact 1.7: Bootlegging and other criminal activity of the Roaring Twenties are plausibly depicted in Fitzgerald's novel.
  Fact 1.8: Fitzgerald uses many societal developments of the 1920s to build the stories of Gatsby.
  Fact 1.9: Fitzgerald uses these societal developments in his novel, from simple details like automobiles to broader themes.
  Fact 1.10: Fitzgerald makes discreet allusions in his novel to the organized crime culture.
  Fact 1.11: The organized crime culture was the source of Gatsby's fortune.
  Fact 1.12: Fitzgerald depicts the garish society of the Roaring Twenties.
  Fact 1.13: Fitzgerald depicts the garish society by placing the book's plotline within the historical context of the era.

Retrieved items:
<item 1>
The Great Gatsby
The Great Gatsby - Wikipedia The Great Gatsby Jump to : navigation , search This article is about the novel . For the film , TV and opera adaptations , see The
Great Gatsby ( disambiguation ) . The Great Gatsby Cover of the first edition in 1925 . Author F. Scott Fitzgerald Cover artist Francis Cugat Country United
States Language English Genre Novel Published April 10 , 1925 ( Charles Scribner 's Sons ) Media type Print ( hardcover & paperback ) Preceded by The Beautiful
and Damned ( 1922 ) Followed by Tender Is the Night ( 1934 ) The Great Gatsby is a 1925 novel written by American author F. Scott Fitzgerald that follows a cast
of characters living in the fictional town of West Egg on prosperous Long Island in the summer of 1922 . The story primarily concerns the young and mysterious
millionaire Jay Gatsby and his quixotic passion and obsession for the beautiful former debutante Daisy Buchanan .
</item 1>

<item 2>
The Great Gatsby
The New York Times . Jump up ^ Bruccoli 2000 , pp. 38 -- 39 Jump up ^ Bruccoli 2000 , p. 45 Jump up ^ Randall , Mónica ( 2003 ) . The Mansions of Long Island 's
Gold Coast . Rizzoli . pp. 275 -- 277 . ISBN 978 - 0 - 8478 - 2649 - 0 . Jump up ^ West , James L.W. , III ( 2000 ) . Trimalchio : An Early Version of The Great
Gatsby . The Cambridge Edition of the Works of F. Scott Fitzgerald . Cover Design by Dennis M. Arnold . Cambridge University Press . p. xi . ISBN 0 - 521 -
89047 - 0 . Retrieved 27 July 2013 . He produces 18,000 words ; most of this material is later discarded , but he salvages the short story `` Absolution , ''
published in June 1924 . Jump up ^ Haglund , David ( 7 May 2013 ) . `` The Forgotten Childhood of Jay Gatsby '' .
</item 2>

<item 3>
The Great Gatsby
Considered to be Fitzgerald 's magnum opus , The Great Gatsby explores themes of decadence , idealism , resistance to change , social upheaval , and excess ,
creating a portrait of the Jazz Age or the Roaring Twenties that has been described as a cautionary tale regarding the American Dream . Fitzgerald -- inspired
by the parties he had attended while visiting Long Island 's north shore -- began planning the novel in 1923 , desiring to produce , in his words , `` something
new -- something extraordinary and beautiful and simple and intricately patterned . '' Progress was slow , with Fitzgerald completing his first draft following
a move to the French Riviera in 1924 . His editor , Maxwell Perkins , felt the book was vague and persuaded the author to revise over the following winter .
Fitzgerald was repeatedly ambivalent about the book 's title and he considered a variety of alternatives , including titles that referenced the Roman character
Trimalchio ; the title he was last documented to have desired was Under the Red , White , and Blue .
</item 3>

<item 4>
The Great Gatsby
The story deals with the limits and realities of America 's myths of social and class mobility ; and the inevitably hopeless lower class aspirations to rise
above the station ( s ) of their birth . The book in stark relief through the narrator , Nick Carraway , observes that : `` ... a sense of the fundamental
decencies is parcelled out unequally at birth . '' Using elements of irony and tragic ending , it also delves into themes of excesses of the rich , and
recklessness of youth . Others , like journalist Nick Gillespie , see The Great Gatsby as a story `` underlying permanence of class differences ; even in the
face of a modern economy 's attempt to assert that the class structure is based ; not on status and inherited position ; but , upon the innovation and the
ability of literally anyone , to succeed by meeting the ever - changing demands and tastes of consumers ' needs . ''
</item 4>

<item 5>
The Great Gatsby
Contents ( hide ) 1 Historical context 2 Plot summary 3 Major characters 4 Writing and production 5 Cover art 6 Title 7 Themes 8 Reception 9 Legacy and modern
analysis 10 Adaptations 10.1 Ballet 10.2 Computer games 10.3 Film and television 10.4 Literature 10.5 Opera 10.6 Radio 10.7 Theater 11 See also 12 Notes 13
References 13.1 Bibliography 14 External links Historical context ( edit ) Set on the prosperous Long Island of 1922 , The Great Gatsby provides a critical
social history of America during the Roaring Twenties within its fictional narrative . That era , known for unprecedented economic prosperity , the evolution of
jazz music flapper culture , new technologies in communication ( motion pictures , broadcast radio , recorded music ) forging a genuine mass culture ; and
bootlegging , along with other criminal activity , is plausibly depicted in Fitzgerald 's novel .
</item 5>

<item 6>
The Great Gatsby
The play failed miserably , and Fitzgerald worked that winter on magazine stories struggling to pay his debt caused by the production . The stories were , in
his words , `` all trash and it nearly broke my heart , '' although included among those stories was `` Winter Dreams '' , which Fitzgerald later described as
`` a sort of first draft of the Gatsby idea '' . After the birth of their child , the Fitzgeralds moved to Great Neck , New York , on Long Island , in October
1922 . The town was used as the scene of The Great Gatsby . Fitzgerald 's neighbors in Great Neck included such prominent and newly wealthy New Yorkers as
writer Ring Lardner , actor Lew Fields , and comedian Ed Wynn . These figures were all considered to be `` new money '' , unlike those who came from Manhasset
Neck or Cow Neck Peninsula , places which were home to many of New York 's wealthiest established families , and which sat across the bay from Great Neck . This
real - life juxtaposition gave Fitzgerald his idea for `` West Egg '' and `` East Egg '' .
</item 6>

<item 7>
The Great Gatsby
In her book Careless People : Murder , Mayhem and the Invention of ' The Great Gatsby ( 2013 ) , Sarah Churchwell speculates that parts of the ending of The
Great Gatsby were based on the Hall - Mills Case . Based on her forensic search for clues , she asserts that the two victims in the Hall - Mills murder case
inspired the characters who were murdered in The Great Gatsby . Plot summary ( edit ) The main events of the novel take place in the summer of 1922 . Nick
Carraway , a Yale graduate and veteran of the Great War from the Midwest -- who serves as the novel 's narrator -- takes a job in New York as a bond salesman .
He rents a small house on Long Island , in the fictional village of West Egg , next door to the lavish mansion of Jay Gatsby , a mysterious multi-millionaire
who holds extravagant parties but does not participate in them . Nick drives around the bay to East Egg for dinner at the home of his cousin , Daisy Fay
Buchanan , and her husband , Tom , a college acquaintance of Nick 's .
</item 7>

<item 8>
The Great Gatsby
The only other titles that seem to fit it are Trimalchio and On the Road to West Egg . I had two others , Gold - hatted Gatsby and The High - bouncing Lover ,
but they seemed too slight . ' Jump up ^ Wulick , Dr. Anna . `` Understanding The Great Gatsby First Line and Epigraph '' . Retrieved 2016 - 12 - 15 . Jump up ^
F. Scott Fitzgerald , Chapter 7 opening sentence , The Great Gatsby Jump up ^ Tanner 's introduction to the Penguin edition ( 2000 ) , p. vii -- viii . Jump up
^ Hill , W. Speed ; Burns , Edward M. ; Shillingsburg , Peter L. ( 2002 ) . Text : An Interdisciplinary Annual of Textual Studies . 14 . University of Michigan
Press . ISBN 0472112724 ... , because in early November he wrote Perkins that `` I have now decided to stick to the title I put on the book . Trimalchio in West
Egg . Jump up ^ Fitzgerald , Francis Scott ; Perkins , Maxwell ( 1971 ) .
</item 8>

<item 9>
The Great Gatsby
In this novel , Great Neck ( King 's Point ) became the `` new money '' peninsula of West Egg and Port Washington ( Sands Point ) the old - money East Egg .
Several mansions in the area served as inspiration for Gatsby 's home , such as Oheka Castle and Beacon Towers , since demolished . By mid-1923 , Fitzgerald had
written 18,000 words for his novel but discarded most of his new story as a false start , some of which resurfaced in the 1924 short story `` Absolution '' .
Work on The Great Gatsby began in earnest in April 1924 . Fitzgerald wrote in his ledger , `` Out of woods at last and starting novel . '' He decided to make a
departure from the writing process of his previous novels and told Perkins that the novel was to be a `` consciously artistic achievement '' and a `` purely
creative work -- not trashy imaginings as in my stories but the sustained imagination of a sincere and yet radiant world . '' He added later , during editing ,
that he felt `` an enormous power in me now , more than I 've ever had . ''
</item 9>

<item 10>
The Great Gatsby
This interpretation asserts that The Great Gatsby captures the American experience because it is a story about change and those who resist it ; whether the
change comes in the form of a new wave of immigrants ( Southern Europeans in the early 20th century , Latin Americans today ) , the nouveau riche , or
successful minorities , Americans from the 1920s to the 21st century have plenty of experience with changing economic and social circumstances . As Gillespie
states , `` While the specific terms of the equation are always changing , it 's easy to see echoes of Gatsby 's basic conflict between established sources of
economic and cultural power and upstarts in virtually all aspects of American society . '' Because this concept is particularly American and can be seen
throughout American history , readers are able to relate to The Great Gatsby ( which has lent the novel an enduring popularity ) . Later critical writings on
The Great Gatsby , following the novel 's revival , focus in particular on Fitzgerald 's disillusionment with the American Dream -- life , liberty and the
pursuit of happiness -- in the context of the hedonistic Jazz Age , a name for the era which Fitzgerald claimed to have coined .
</item 10>

<item 11>
The Great Gatsby
Retrieved 22 May 2013 . ( Donald Skemer ( introduced 12 : 59 ) speaking ) He went through many many titles , uh , including Under the Red , White , and Blue and
Trimalchio and Gold - hatted Gatsby ... ( James West ( introduced at 12 : 11 ) speaking ) The High Bouncing Lover . And , uh , he in the end did n't think that
The Great Gatsby was a very good title , was dissatisfied with it . Jump up ^ `` The girl at the Grand Palais '' . The Economist. 22 December 2012 . Retrieved
27 March 2013 . ^ Jump up to : Vanderbilt , Arthur T. ( 1999 ) . The Making of a Bestseller : From Author to Reader . McFarland . p. 96 . ISBN 0786406631 . A
week later , in his next letter , he was floundering : ' I have not decided to stick to the title I put on the book , Trimalchio in West Egg .
</item 11>

<item 12>
The Great Gatsby
Fitzgerald uses many of these societal developments of the 1920s that were to build Gatsby 's stories from many of the simple details like automobiles to
broader themes like Fitzgerald 's discreet allusions to the organized crime culture which was the source of Gatsby 's fortune . Fitzgerald depicts the garish
society of the Roaring Twenties by placing the book 's plotline within the historical context of the era . Fitzgerald 's visits to Long Island 's north shore
and his experience attending parties at mansions inspired The Great Gatsby 's setting . Today , there are a number of theories as to which mansion was the
inspiration for the book . One possibility is Land 's End , a notable Gold Coast Mansion where Fitzgerald may have attended a party . Many of the events in
Fitzgerald 's early life are reflected throughout The Great Gatsby . Fitzgerald was a young man from Minnesota , and like Nick , he was educated at an Ivy
League school , Princeton ( in Nick 's case , Yale ) .
</item 12>

<item 13>
The Great Gatsby
Soon after this burst of inspiration , work slowed while the Fitzgeralds made a move to the French Riviera , where a serious crisis in their relationship soon
developed . By August , however , Fitzgerald was hard at work and completed what he believed to be his final manuscript in October , sending the book to his
editor , Maxwell Perkins , and agent , Harold Ober , on October 30 . The Fitzgeralds then moved to Rome for the winter . Fitzgerald made revisions through the
winter after Perkins informed him in a November letter that the character of Gatsby was `` somewhat vague '' and Gatsby 's wealth and business , respectively ,
needed `` the suggestion of an explanation '' and should be `` adumbrated '' . Content after a few rounds of revision , Fitzgerald returned the final batch of
revised galleys in the middle of February 1925 . Fitzgerald 's revisions included an extensive rewriting of Chapter VI and VIII . Despite this , he refused an
offer of $10,000 for the serial rights in order not to delay the book 's publication . He had received a $3,939 advance in 1923 and $1,981.25 upon publication .
</item 13>

<item 14>
The Great Gatsby
Prestwick House , Inc . ISBN 978 - 1 - 58049 - 174 - 7 . External links ( edit ) Bibliowiki has original media or text related to this article : The Great
Gatsby ( in the public domain in Canada ) Wikiquote has quotations related to : The Great Gatsby The Great Gatsby overview Fitzgerald , F. Scott . The Great
Gatsby ( plain text ed . ) . Project Gutenberg Australia . `` In Gatsby 's Tracks -- Locating the Valley of Ashes '' . litkicks.com . The Great Gatsby Play --
Authorized and Granted Exclusive Rights by the Fitzgerald Estate Conversations from Penn State : Writers of the Lost Generation with Linda Patterson Miller
discussing F. Scott Fitzgerald and his relationships with other writers of the `` Lost Generation '' Oloizia , Jeff ; Dhanraj , Emanuel ( 9 April 2013 ) . `` A
Book by Its Covers '' ( interactive photo gallery ) . T : The New York Times Style Magazine . An Index to The Great Gatsby The Great Gatsby by F.
</item 14>

<item 15>
The Great Gatsby
Jay Gatsby ( originally James `` Jimmy '' Gatz ) -- a young , mysterious millionaire with shady business connections ( later revealed to be a bootlegger ) ,
originally from North Dakota . He is obsessed with Daisy Buchanan , a beautiful debutante from Louisville , Kentucky whom he had met when he was a young
military officer stationed at the Army 's Camp Taylor in Louisville during World War I. Fitzgerald himself was actually based at Camp Taylor in Louisville when
he was in the Army and makes various references to Louisville in the novel , including the Seelbach Hotel where the Buchanan party stayed while in town for Tom
and Daisy 's wedding . The character is based on the bootlegger and former World War I officer , Max Gerlach , according to Some Sort of Epic Grandeur , Matthew
J. Bruccoli 's biography of F. Scott Fitzgerald . Gatsby is said to have briefly studied at Trinity College , Oxford in England after the end of World War I .
Daisy Fay Buchanan -- an attractive and effervescent , if shallow and self - absorbed , young Louisville , Kentucky debutante and socialite , identified as a
flapper .
</item 15>

<item 16>
The Great Gatsby
p. 87 . ISBN 9781438108452 . He settled on The Great Gatsby in December 1924 , but in January and March 1925 he continued to express his concern to Perkins
about the title , cabling from CAPRI on March 19 : ' CRAZY ABOUT TITLE UNDER THE RED WHITE AND BLUE STOP WHART ( sic ) WOULD DELAY BE ' Jump up ^ Lipton ,
Gabrielle . `` Where Is Jay Gatsby 's Mansion ? '' . slate.com . The Slate Group , a Division of the Washington Post Company . Retrieved 6 May 2013 . However ,
nearing the time of publication , Fitzgerald , who despised the title The Great Gatsby and toiled for months to think of something else , wrote to Perkins that
he had finally found one : Under the Red , White , and Blue . Unfortunately , it was too late to change . Jump up ^ Churchwell , Sarah ( 3 May 2013 ) . `` What
makes The Great Gatsby great ? '' . The Guardian . Retrieved 11 October 2013 .
</item 16>

<item 17>
The Great Gatsby
Although this passage has some resemblance to the painting , a closer explanation can be found in the description of Daisy Buchanan as the `` girl whose
disembodied face floated along the dark cornices and blinding signs . '' Ernest Hemingway wrote in A Moveable Feast that when Fitzgerald lent him a copy of The
Great Gatsby to read , he immediately disliked the cover , but `` Scott told me not to be put off by it , that it had to do with a billboard along a highway in
Long Island that was important in the story . He said he had liked the jacket and now he did n't like it . '' Title ( edit ) Fitzgerald had difficulty choosing
a title for his novel and entertained many choices before reluctantly choosing The Great Gatsby , a title inspired by Alain - Fournier 's Le Grand Meaulnes .
Prior , Fitzgerald shifted between Gatsby ; Among Ash - Heaps and Millionaires ; Trimalchio ; Trimalchio in West Egg ; On the Road to West Egg ; Under the Red ,
White , and Blue ; Gold - Hatted Gatsby ; and The High - Bouncing Lover .
</item 17>

<item 18>
The Great Gatsby
They introduce Nick to Jordan Baker , an attractive , cynical young golfer with whom Nick begins a romantic relationship . She reveals to Nick that Tom has a
mistress , Myrtle Wilson , who lives in the `` valley of ashes '' , an industrial dumping ground between West Egg and New York City . Not long after this
revelation , Nick travels to New York City with Tom and Myrtle to an apartment Tom keeps for his affairs with Myrtle and others . At Tom 's New York apartment ,
a vulgar and bizarre party takes place . It ends with Tom breaking Myrtle 's nose after she annoys him by saying Daisy 's name several times . The Plaza Hotel
in the early - 1920s As the summer progresses , Nick eventually receives an invitation to one of Gatsby 's parties . Nick encounters Jordan Baker at the party ,
and they meet Gatsby himself , an aloof and surprisingly young man who recognizes Nick from their same division in the Great War . Through Jordan , Nick later
learns that Gatsby knew Daisy through a purely chance meeting in 1917 , when Daisy and her friends were doing volunteer services ' work with young Officers
headed to Europe .
</item 18>

<item 19>
The Great Gatsby
From their brief meetings and casual encounters at that time , Gatsby became ( and still is ) deeply in love with Daisy . Even more , he became obsessed with
the idea of her , and the ideal of living in the world he saw her living in , as the fulfillment of all the possible dreams he could ever have . Jordan confides
in Nick that the only reason Gatsby bought the mansion is because it was across the bay from Tom and Daisy 's home , and that Gatsby 's extravagant lifestyle
and wild parties were an attempt to impress Daisy and raise her curiosity about her `` anonymous '' neighbor across the bay . Gatsby had hoped that one day
curiosity would have brought the unsuspecting Daisy to appear at his doorstep , and thereby he 'd be able to present himself as a `` new man '' , now of wealth
and position , and now able to join her at her side and within her world . That however never played out , and although Tom had been invited ( as a guest of
Jordan 's ) to a Gatsby party and had attended more than one of them , both he and Daisy had ( for different reasons ) never responded affirmatively to an RSVP
to attend as the Buchanans ( Mr.
</item 19>

<item 20>
The Great Gatsby
Nick stages an unsettlingly small funeral for Gatsby in which none of Gatsby 's associates or partygoers attend . Later , Nick runs into Tom in New York and
finds out that Tom had told George that Gatsby was Myrtle 's secret lover and that Gatsby had killed her , then gave Gatsby 's address to George . Nick breaks
up with Jordan , and , disillusioned with the East , moves back to the Midwest . Major characters ( edit ) Nick Carraway -- a Yale graduate originating from the
Midwest , a World War I veteran , and , at the start of the plot , a newly arrived resident of West Egg , who is aged 29 ( later 30 ) . He also serves as the
first - person narrator of the novel . He is Gatsby 's next - door neighbor and a bond salesman . He is easy - going , occasionally sarcastic , and somewhat
optimistic , although this latter quality fades as the novel progresses . He is a more grounded character than the others , and more practical , and is always
in awe of other character 's lifestyles and morals .
</item 20>
=== END ITEM id=eaf8894426450114 ===
