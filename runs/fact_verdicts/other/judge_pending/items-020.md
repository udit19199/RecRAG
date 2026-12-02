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

=== ITEM id=42603e738a34953c ===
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
About 700,000 years ago , a new Lower Paleolithic tool , the hand ax , appeared . The earliest European hand axes are assigned to the Abbevillian industry ,
which developed in northern France in the valley of the Somme River ; a later , more refined hand - ax tradition is seen in the Acheulian industry , evidence of
which has been found in Europe , Africa , the Middle East , and Asia . Some of the earliest known hand axes were found at Olduvai Gorge ( Tanzania ) in
association with remains of H. erectus . Alongside the hand - axe tradition there developed a distinct and very different stone - tool industry , based on
flakes of stone : special tools were made from worked ( carefully shaped ) flakes of flint . In Europe , the Clactonian industry is one example of a flake
tradition . The early flake industries probably contributed to the development of the Middle Paleolithic flake tools of the Mousterian industry , which is
associated with the remains of Neanderthal man . This is a Mode 1 , or Oldowan , stone tool from the western Sahara .
</item 1>

<item 2>
Forensic firearm examination
1471 of 2007 . Retrieved on June 18 , 2016 . Jump up ^ Mather , Kate ( January 23 , 2014 ) . `` Smith & Wesson says it wo n't follow California ' microstamping
' law '' . Los Angeles Times . Retrieved June 18 , 2016 . ^ Jump up to : DiMaio , Vincent J.M. ( 2016 ) . Gunshot Wounds : Practical Aspects of Firearms ,
Ballistics , and Forensic Techniques ( 3rd ed . ) . CRC Press . Retrieved June 4 , 2016 . ^ Jump up to : `` Firearms & Tool Mark '' . North Carolina Department
of Justice . Retrieved June 4 , 2016 . ^ Jump up to : `` Firearms and Toolmarks in the FBI Laboratory '' . Forensic Science Communications . 2 ( 2 ) . April
2000 . Archived from the original on September 20 , 2015 . Retrieved June 5 , 2016 . Jump up ^ Fisher , Barry A.J.
</item 2>

<item 3>
Stone Age
There is additional evidence that Oldowan , or Mode 1 , tools were utilized in `` percussion technology '' ; that is , they were designed to be gripped at the
blunt end and strike something with the edge , from which use they were given the name of choppers . Modern science has been able to detect mammalian blood
cells on Mode 1 tools at Sterkfontein , Member 5 East , in South Africa . As the blood must have come from a fresh kill , the tool users are likely to have done
the killing and used the tools for butchering . Plant residues bonded to the silicon of some tools confirm the use to chop plants . Although the exact species
authoring the tools remains unknown , Mode 1 tools in Africa were manufactured and used predominantly by Homo habilis . They can not be said to have developed
these tools or to have contributed the tradition to technology . They continued a tradition of yet unknown origin . As chimpanzees sometimes naturally use
percussion to extract or prepare food in the wild , and may use either unmodified stones or stones that they have split , creating an Oldowan tool , the
tradition may well be far older than its current record .
</item 3>

<item 4>
Stone Age
This is a Mode 1 , or Oldowan , stone tool from the western Sahara . Oldowan in Africa Main article : Oldowan The earliest documented stone tools have been
found in eastern Africa , manufacturers unknown , at the 3.3 million year old site of Lomekwi 3 in Kenya . Better known are the later tools belonging to an
industry known as Oldowan , after the type site of Olduvai Gorge in Tanzania . The tools were formed by knocking pieces off a river pebble , or stones like it ,
with a hammerstone to obtain large and small pieces with one or more sharp edges . The original stone is called a core ; the resultant pieces , flakes .
Typically , but not necessarily , small pieces are detached from a larger piece , in which case the larger piece may be called the core and the smaller pieces
the flakes . The prevalent usage , however , is to call all the results flakes , which can be confusing . A split in half is called bipolar flaking .
Consequently , the method is often called `` core - and - flake '' .
</item 4>

<item 5>
Forensic firearm examination
The invention of the comparison microscope by Calvin Goddard and Phillip O. Gravelle in 1925 modernized the forensic examination of firearms . Simultaneous
comparison of two different objects at the same time allowed to closely examine striations for matches and therefore make a more definitive statement as to
whether or not they matched . One of the first true tests of this new technology was in the aftermath of the Saint Valentine 's Day Massacre in 1929 . During
the Prohibition Era , competing gang members were fighting over bootlegging operations within the city of Chicago . Members of the Chicago Outfit and the Egan
's Rats led by Al Capone attempted to remove all competition from Chicago by eliminating the North Side Gang leader Bugs Moran . The massacre missed Moran , who
was not present , but killed seven members of the North Side Gang . The murderers attempted to cover up their crime by posing as police officers , even dressing
in police uniforms . Witnesses saw two `` officers '' leaving the scene , which implicated the Chicago police department as the perpetrators of the massacre .
High levels of police corruption during that time period made it seem likely that the police department committed the killings .
</item 5>

<item 6>
Stone Age
Similarly there is no evidence that the Mediterranean was passable at Gibraltar or anywhere else to H. erectus or earlier hominans . They might have reached
Italy and Spain along the coasts . In northern Europe pebble tools are found earliest at Happisburgh , United Kingdom , from 0.8 mya . The last traces are from
Kent 's Cavern , dated 0.5 mya . By that time H. erectus is regarded as having been extinct ; however , a more modern version apparently had evolved , Homo
heidelbergensis , who must have inherited the tools . He also explains the last of the Acheulean in Germany at 0.4 mya . In the late 19th and early 20th
centuries archaeologists worked on the assumptions that a succession of Hominans and cultures prevailed , that one replaced another .
</item 6>

<item 7>
Stone Age
It is dated 1.53 -- 1.27 mya . The date of the tools therefore probably does not exceed 1.5 mya ; 1.4 is often given as a date . This chronology , which is
definitely later than in Kenya , supports the `` out of Africa '' hypothesis for Acheulean , if not for the Hominans . A Biface ( trihedral ) from Amar Merdeg
at Zagros foothill , Ilam , National Museum of Iran From Southwest Asia , as the Levant is now called , the Acheulean extended itself more slowly eastward ,
arriving at Isampur , India , about 1.2 mya . It does not appear in China and Korea until after 1mya and not at all in Indonesia . There is a discernible
boundary marking the furthest extent of the Acheulean eastward before 1 mya , called the Movius Line , after its proposer , Hallam L. Movius . On the east side
of the line the small flake tradition continues , but the tools are additionally worked Mode 1 , with flaking down the sides .
</item 7>

<item 8>
Stone Age
106 Jump up ^ Barham & Mitchell 2008 , p. 147 Jump up ^ BBC News , 21 / 05 / 2015 : Oldest stone tools pre-date earliest humans ^ Jump up to : Harmand , Sonia ;
et al. ( 21 May 2015 ) . `` 3.3 - million - year - old stone tools from Lomekwi 3 , West Turkana , Kenya '' . Nature . 521 : 310 -- 315 . PMID 25993961 . doi :
10.1038 / nature14464 . Jump up ^ Rogers & Semaw 2009 , pp. 162 -- 163 Jump up ^ Rogers & Semaw 2009 , p. 155 Jump up ^ As to whether aethiopicus is the genus
Australopithecus or the genus Paranthropus , broken out to include the more robust forms , anthropological opinion is divided and both usages occur in the
professional sources . Jump up ^ Rogers & Semaw 2009 , p. 164 Jump up ^ `` Neolithic Vinca was a metallurgical culture '' . Archaeo News . Reuters.
</item 8>

<item 9>
Stone Age
Today the presence of multiple hominans living contemporaneously near each other for long periods is accepted as proved true ; moreover , by the time the
previously assumed `` earliest '' culture arrived in northern Europe , the rest of Africa and Eurasia had progressed to the Middle and Upper Palaeolithic , so
that across the earth all three were for a time contemporaneous . In any given region there was a progression from Oldowan to Acheulean , Lower to Upper , no
doubt . Acheulean in Africa Main article : Acheulean An Acheulean tool , not worked over the entire surface The end of Oldowan in Africa was brought on by the
appearance of Acheulean , or Mode 2 , stone tools . The earliest known instances are in the 1.7 -- 1.6 mya layer at Kokiselei , West Turkana , Kenya . At
Sterkfontein , South Africa , they are in Member 5 West , 1.7 -- 1.4 mya . The 1.7 is a fairly certain , fairly standard date . Mode 2 is often found in
association with H. erectus .
</item 9>

<item 10>
Stone Age
Some Oldowan tools are more carefully prepared to form a more regular edge . One distinguishing criterion is the size of the flakes . In contrast to the Oldowan
`` small flake '' tradition , Acheulean is `` large flake : '' `` The primary technological distinction remaining between Oldowan and the Acheulean is the
preference for large flakes ( > 10 cm ) as blanks for making large cutting tools ( handaxes and cleavers ) in the Acheulean . '' `` Large Cutting Tool ( LCT )
'' has become part of the standard terminology as well . In North Africa , the presence of Mode 2 remains a mystery , as the oldest finds are from Thomas Quarry
in Morocco at 0.9 mya . Archaeological attention , however , shifts to the Jordan Rift Valley , an extension of the East African Rift Valley ( the east bank of
the Jordan is slowly sliding northward as East Africa is thrust away from Africa ) . Evidence of use of the Nile Valley is in deficit , but Hominans could
easily have reached the palaeo - Jordan river from Ethiopia along the shores of the Red Sea , one side or the other .
</item 10>

<item 11>
Forensic firearm examination
Further evidence that the bullet maker was the perpetrator was found in his home and he was convicted . As manufacturing and automation replaced hand tools ,
the ability to compare bullets became impossible due to the standardization of molds within a specific company . However , experts in the field postulated that
there were microscopic differences on each barrel left during the manufacturing process . These differences were a result of wear on the machines and since each
new weapon caused a tiny amount of wear , each barrel would be slightly different from every other barrel produced by that company . Also , each bullet fired
from a specific barrel would be printed with the same marks , allowing investigators to identify the weapon that fired a specific bullet . One of the first uses
of this knowledge was in 1915 to exonerate Charles Stielow of the murder of his neighbors . Stielow was sentenced to death and appealed to Charles S. Whitman ,
the Governor of New York , who was not convinced by the evidence used to convict Stielow . Whitman halted the execution until an inquiry could be conducted and
after further examination it was shown that Stielow 's firearm could not have fired the bullets recovered from the victims .
</item 11>

<item 12>
Stone Age
Prior to the discovery of these `` Lomekwian '' tools , the oldest known stone tools had been found at several sites at Gona , Ethiopia , on the sediments of
the paleo - Awash River , which serve to date them . All the tools come from the Busidama Formation , which lies above a disconformity , or missing layer ,
which would have been from 2.9 to 2.7 mya . The oldest sites containing tools are dated to 2.6 -- 2.55 mya . One of the most striking circumstances about these
sites is that they are from the Late Pliocene , where previous to their discovery tools were thought to have evolved only in the Pleistocene . Excavators at the
locality point out that : `` ... the earliest stone tool makers were skilled flintknappers ... The possible reasons behind this seeming abrupt transition from
the absence of stone tools to the presence thereof include ... gaps in the geological record . '' The species who made the Pliocene tools remains unknown .
</item 12>

<item 13>
Stone Age
Mode 2 is often found in association with H. erectus . It makes sense that the most advanced tools should have been innovated by the most advanced Hominan ;
consequently , they are typically given credit for the innovation . A Mode 2 tool is a biface consisting of two concave surfaces intersecting to form a cutting
edge all the way around , except in the case of tools intended to feature a point . More work and planning go into the manufacture of a Mode 2 tool . The
manufacturer hits a slab off a larger rock to use as a blank . Then large flakes are struck off the blank and worked into bifaces by hard - hammer percussion on
an anvil stone . Finally the edge is retouched : small flakes are hit off with a bone or wood soft hammer to sharpen or resharpen it . The core can be either
the blank or another flake . Blanks are ported for manufacturing supply in places where nature has provided no suitable stone . Although most Mode 2 tools are
easily distinguished from Mode 1 , there is a close similarity of some Oldowan and some Acheulean , which can lead to confusion .
</item 13>

<item 14>
Forensic firearm examination
Matching striations can be seen . Spent cartridges found at a scene can be examined for physical evidence such as fingerprints or compared to samples that match
them to a weapon . The examination of the cartridge relies on the unique tool marks left by the various parts of the weapon including the firing pin and the
ejector in semi and fully automatic firearms . These markings can be compared and matched to known exemplars fired from the same weapon using the same parts .
The examination of the marks left on the cartridge is done using a comparison microscope . Examiners view the questioned cartridge and the known exemplar
simultaneously , looking for similar microscopic marks left during the firing process . Example of microstamping . Insert shows a close up of the serial number
imprinted into the cartridge . Cartridges are also routinely examined for fingerprints as the act of loading the ammunition into the magazine , or chamber ,
leaves recoverable impressions . These fingerprints can survive the firing processes and , while a rare occurrence , fingerprints have been obtained from
cartridges recovered from the scene . Cartridges are subjected to cyanoacrylate fuming and examined for any usable prints .
</item 14>

<item 15>
Stone Age
- stone Storage pit Hunting Arrow Boomerang throwing stick Bow and arrow history Nets Spear Spear - thrower baton harpoon woomera Schöningen Spears Projectile
points Arrowhead Bare Island Cascade Clovis Cresswell Cumberland Eden Folsom Lamoka Manis Site Plano Transverse arrowhead Systems Game drive system Buffalo jump
Toolmaking Earliest toolmaking Oldowan Acheulean Mousterian Clovis culture Cupstone Fire hardening Gravettian culture Hafting Hand axe Grooves Langdale axe
industry Levallois technique Lithic core Lithic reduction analysis debitage flake Lithic technology Magdalenian culture Metallurgy Microblade technology Mining
Prepared - core technique Solutrean industry Striking platform Tool stone Uniface Yubetsu technique Other tools Adze Awl bone Axe Bannerstone Blade prismatic
Bone tool Bow drill Burin Canoe Oar Pesse canoe Chopper tool Cleaver Denticulate tool Fire plough Fire - saw Hammerstone Knife Microlith Quern - stone Racloir
Rope Scraper side Stone tool Tally stick Weapons Wheel illustration Architecture Ceremonial Göbekli Tepe Kiva Standing stones megalith row Stonehenge Pyramid
Dwellings Neolithic architecture British
</item 15>

<item 16>
Forensic firearm examination
1 Magnetic particle inspection 2.2. 2 Chemical restoration 3 Examination of cartridges 4 Examination of bullets 4.1 Class characteristics 4.2 Individual
characteristics 5 Striation databasing 6 Criticisms 7 See also 8 References History ( edit ) The ability to compare ammunition is a direct result of the
invention of rifling around the turn of the 16th century . By forcing the bullet to spin as it travels down the barrel of the weapon the bullet 's accuracy
greatly increases . At the same time , the rifling leaves marks on the bullet that are indicative of that particular barrel . Prior to mass production of
firearms , each barrel and bullet mold was hand made by gunsmiths making them unique . The first successful documented case of forensic firearm examination
occurred in 1835 when a member of the Bow Street Runners in London matched a recovered bullet from a murder victim to a specific mold in a suspect 's home
confirming that he made the bullet . Further evidence that the bullet maker was the perpetrator was found in his home and he was convicted .
</item 16>

<item 17>
Stone Age
Starting in the grasslands of the rift , Homo erectus , the predecessor of modern humans , found an ecological niche as a tool - maker and developed a
dependence on it , becoming a `` tool equipped savanna dweller . '' Stone Age in archaeology Beginning of the Stone Age Obsidian projectile point The oldest
indirect evidence found of stone tool use is fossilised animal bones with tool marks ; these are 3.4 million years old and were found in the Lower Awash Valley
in Ethiopia . Archaeological discoveries in Kenya in 2015 , identifying possibly the oldest known evidence of hominin use of tools to date , have indicated that
Kenyanthropus platyops ( a 3.2 to 3.5 - million - year - old Pliocene hominin fossil discovered in Lake Turkana , Kenya in 1999 ) may have been the earliest
tool - users known . The oldest stone tools were excavated from the site of Lomekwi 3 in West Turkana , northwestern Kenya , and date to 3.3 million years old .
</item 17>

<item 18>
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
</item 18>

<item 19>
Stone Age
H. erectus is dated 1.8 -- 0.6 mya . According to this chronology Mode 1 was inherited by Homo from unknown Hominans , probably Australopithecus and
Paranthropus , who must have continued on with Mode 1 and then with Mode 2 until their extinction no later than 1.1 mya . Meanwhile , living contemporaneously
in the same regions H. habilis inherited the tools around 2.3 mya . At about 1.9 mya H. erectus came on stage and lived contemporaneously with the others . Mode
1 was now being shared by a number of Hominans over the same ranges , presumably subsisting in different niches , but the archaeology is not precise enough to
say which . Oldowan out of Africa Tools of the Oldowan tradition first came to archaeological attention in Europe , where , being intrusive and not well defined
, compared to the Acheulean , they were puzzling to archaeologists .
</item 19>

<item 20>
Stone Age
21 Jump up ^ Belmaker 2006 , p. 20 Jump up ^ `` Acheulian stone tools discovered near Chennai '' . The Hindu . Jump up ^ `` Bose , China '' . What Does It Mean
to be Human ? . Smithsonian National Museum of Natural History . Jump up ^ Dalton , Rex ( 2 September 2009 ) . `` Europe 's oldest axes discovered '' . Nature
News . Nature . doi : 10.1038 / news. 2009.878 . Jump up ^ Giovanni Muttoni ; et al. ( 2009 ) . `` Pleistocene magnetochronology of early hominid sites at
Ceprano and Fontana Ranuccio , Italy '' ( PDF ) . Earth and Planetary Science Letters. 286 : 255 -- 268 . Bibcode : 2009E&PSL. 286 ... 255M . doi : 10.1016 / j.
epsl. 2009.06. 032 . Jump up ^ Bowler , J.M. ; Johnston , H. ; Olley , J.M.
</item 20>
=== END ITEM id=42603e738a34953c ===

=== ITEM id=856f8b4f007d0a24 ===
Gold sentences and facts:
Sentence 0: Driver Seasons Entries Podiums Percentage Michael Schumacher 1991 -- 2006 , 2010 -- 2012 308 155 7001503200000000000 ♠ 50.32 % Lewis Hamilton 2007 -- 2018 211 119 7001564000000000000 ♠ 56.40 % Alain Prost 1980 -- 1991 , 1993 202 106 7001524800000099999 ♠ 52.48 % Sebastian Vettel 2007 -- 2018 202 101 7001500000000000000 ♠ 50.00 % 5 Fernando Alonso 2001 , 2003 -- 2018 296 97 7001327700000000000 ♠ 32.77 % 6 Kimi Räikkönen 2001 -- 2009 , 2012 -- 2018 276 93 7001337000000000000 ♠ 33.70 % 7 Ayrton Senna 1984 -- 1994 162 80 7001493800000000000 ♠ 49.38 % 8 Rubens Barrichello 1993 -- 2011 326 68 7001208600000000000 ♠ 20.86 % 9 David Coulthard 1994 -- 2008 247 62 7001251000000000000 ♠ 25.10 % 10 Nelson Piquet 1978 -- 1991 207 60 7001289900000000000 ♠ 28.99 % Source :
  Fact 0.0: The table lists drivers with their seasons, entries, podiums, and percentage.
  Fact 0.1: Michael Schumacher raced in the seasons 1991 to 2006 and 2010 to 2012.
  Fact 0.2: Michael Schumacher had 308 entries.
  Fact 0.3: Michael Schumacher had 155 podiums.
  Fact 0.4: Michael Schumacher has a percentage of 50.32%.
  Fact 0.5: Lewis Hamilton raced in the seasons 2007 to 2018.
  Fact 0.6: Lewis Hamilton had 211 entries.
  Fact 0.7: Lewis Hamilton had 119 podiums.
  Fact 0.8: Lewis Hamilton has a percentage of 56.40%.
  Fact 0.9: Alain Prost raced in the seasons 1980 to 1991 and 1993.
  Fact 0.10: Alain Prost had 202 entries.
  Fact 0.11: Alain Prost had 106 podiums.
  Fact 0.12: Alain Prost has a percentage of 52.48%.
  Fact 0.13: Sebastian Vettel raced in the seasons 2007 to 2018.
  Fact 0.14: Sebastian Vettel had 202 entries.
  Fact 0.15: Sebastian Vettel had 101 podiums.
  Fact 0.16: Sebastian Vettel has a percentage of 50.00%.
  Fact 0.17: Fernando Alonso is ranked 5th in the table.
  Fact 0.18: Fernando Alonso raced in the seasons 2001 and 2003 to 2018.
  Fact 0.19: Fernando Alonso had 296 entries.
  Fact 0.20: Fernando Alonso had 97 podiums.
  Fact 0.21: Fernando Alonso has a percentage of 32.77%.
  Fact 0.22: Kimi Räikkönen is ranked 6th in the table.
  Fact 0.23: Kimi Räikkönen raced in the seasons 2001 to 2009 and 2012 to 2018.
  Fact 0.24: Kimi Räikkönen had 276 entries.
  Fact 0.25: Kimi Räikkönen had 93 podiums.
  Fact 0.26: Kimi Räikkönen has a percentage of 33.70%.
  Fact 0.27: Ayrton Senna is ranked 7th in the table.
  Fact 0.28: Ayrton Senna raced in the seasons 1984 to 1994.
  Fact 0.29: Ayrton Senna had 162 entries.
  Fact 0.30: Ayrton Senna had 80 podiums.
  Fact 0.31: Ayrton Senna has a percentage of 49.38%.
  Fact 0.32: Rubens Barrichello is ranked 8th in the table.
  Fact 0.33: Rubens Barrichello raced in the seasons 1993 to 2011.
  Fact 0.34: Rubens Barrichello had 326 entries.
  Fact 0.35: Rubens Barrichello had 68 podiums.
  Fact 0.36: Rubens Barrichello has a percentage of 20.86%.
  Fact 0.37: David Coulthard is ranked 9th in the table.
  Fact 0.38: David Coulthard raced in the seasons 1994 to 2008.
  Fact 0.39: David Coulthard had 247 entries.
  Fact 0.40: David Coulthard had 62 podiums.
  Fact 0.41: David Coulthard has a percentage of 25.10%.
  Fact 0.42: Nelson Piquet is ranked 10th in the table.
  Fact 0.43: Nelson Piquet raced in the seasons 1978 to 1991.
  Fact 0.44: Nelson Piquet had 207 entries.
  Fact 0.45: Nelson Piquet had 60 podiums.
  Fact 0.46: Nelson Piquet has a percentage of 28.99%.
  Fact 0.47: The table ends with a 'Source' label that has no source given.

Retrieved items:
<item 1>
List of Formula One driver records
Most races without a pole position ( edit ) Driver Entries Starts Best grid position Johnny Herbert 165 161 4th Martin Brundle 158 3rd Derek Warwick 162 147 3rd
Olivier Panis 158 157 3rd 5 Eddie Irvine 148 147 2nd 6 Eddie Cheever 143 132 2nd 7 Sergio Pérez 140 137 4th 8 Adrian Sutil 128 128 2nd 9 Romain Grosjean 127 125
2nd 10 Pierluigi Martini 124 119 2nd Source : Fastest laps ( edit ) Total fastest laps ( edit ) Main article : List of Formula One drivers who set a fastest lap
Driver Fastest laps Starts Percentage Michael Schumacher 77 306 7001251600000000000 ♠ 25.16 % Kimi Räikkönen 45 274 7001164200000000000 ♠ 16.42 % Alain Prost 41
199 7001206000000000000 ♠ 20.
</item 1>

<item 2>
List of Formula One driver records
43 days 1959 United States Grand Prix 10 Jacques Laffite 41 years , 319 days 1985 European Grand Prix Source : Podium finishes ( edit ) Total podium finishes (
edit ) Driver Seasons Entries Podiums Percentage Michael Schumacher 1991 -- 2006 , 2010 -- 2012 308 155 7001503200000000000 ♠ 50.32 % Lewis Hamilton 2007 --
2018 211 119 7001564000000000000 ♠ 56.40 % Alain Prost 1980 -- 1991 , 1993 202 106 7001524800000099999 ♠ 52.48 % Sebastian Vettel 2007 -- 2018 202 101
7001500000000000000 ♠ 50.00 % 5 Fernando Alonso 2001 , 2003 -- 2018 296 97 7001327700000000000 ♠ 32.77 % 6 Kimi Räikkönen 2001 -- 2009 ,
</item 2>

<item 3>
List of Formula One driver records
-- 2013 215 9 42 6 Felipe Massa 2002 , 2004 -- 2017 269 11 41 7 Riccardo Patrese 1977 -- 1993 256 6 37 8 Jacques Laffite 1974 -- 1986 176 6 32 Jean Alesi 1989
-- 2001 201 10 Juan Pablo Montoya 2001 -- 2006 94 7 30 Source : Most races before scoring a podium finish ( edit ) Entry Driver Race 91st race Martin Brundle
1992 French Grand Prix 73rd race Mika Salo 1999 German Grand Prix 68th race Jenson Button 2004 Malaysian Grand Prix 67th race Johnny Herbert 1995 Spanish Grand
Prix Pedro de la Rosa 2006 Hungarian Grand Prix 6 60th race Gianni Morbidelli 1995 Australian Grand Prix 7 57th race Felipe Massa 2006 European Grand Prix 8
56th race Mark Webber 2005 Monaco Grand Prix 9 55th race Kamui Kobayashi 2012 Japanese Grand Prix Daniel Ricciardo 2014 Spanish Grand Prix Source : Points (
edit ) Throughout the history of the World Championship ,
</item 3>

<item 4>
List of Formula One driver records
-- 2012 Indian Grand Prix 6 Jim Clark 186 1963 Mexican Grand Prix -- 1964 Monaco Grand Prix 7 Jim Clark 165 1963 Belgian Grand Prix -- 1963 French Grand Prix 8
Kimi Räikkönen 162 2005 Spanish Grand Prix -- 2005 European Grand Prix 9 Mark Webber 159 2010 Spanish Grand Prix -- 2010 Turkish Grand Prix 10 Alain Prost 156
1988 Portuguese Grand Prix -- 1988 Japanese Grand Prix Source : Multiple driver records ( edit ) Pole and win in Same race ( edit ) Driver Races Michael
Schumacher 40 Lewis Hamilton Sebastian Vettel 30 Ayrton Senna 29 5 Alain Prost 18 6 Nigel Mansell 17 7 Jim Clark 15 Juan Manuel Fangio Nico Rosberg 10 Fernando
Alonso 14 Sources : Most wins from pole position in a season ( edit ) Driver Season Entries Wins from pole Nigel Mansell 1992 16 9 Sebastian Vettel 2011 19
Michael Schumacher 18 8 Sebastian Vettel 2013 19 Lewis Hamilton 2017 20 6 Ayrton
</item 4>

<item 5>
List of Formula One driver records
17 17 Sebastian Vettel 2011 19 Lewis Hamilton 2015 2016 21 5 Sebastian Vettel 2013 19 16 Lewis Hamilton 2014 Nico Rosberg 2016 21 8 Michael Schumacher 18 15
Fernando Alonso 2005 19 Nico Rosberg 2014 2015 Source needed Most consecutive podium finishes ( edit ) Driver Season Consecutive podium finishes Podiums Michael
Schumacher 2001 -- 2002 2001 United States -- 2002 Japanese 19 Lewis Hamilton 2014 -- 2015 2014 Italian -- 2015 British 16 Fernando Alonso 2005 -- 2006 2005
Turkish -- 2006 Canadian 15 Sebastian Vettel 2010 -- 2011 2010 Brazilian -- 2011 British 11 2013 2013 German -- 2013 Brazilian 6 Jim Clark 1963 1963 Belgian --
1963 South African 9 Niki Lauda 1975 -- 1976 1975 Italian -- 1976 Swedish Nelson Piquet 1987 Monaco -- 1987 Portuguese Michael Schumacher 2000 --
</item 5>

<item 6>
List of Formula One driver records
( edit ) ( only the first podium finish for each driver is listed ) Driver Age Place Race Max Verstappen 18 years , 228 days 1st 2016 Spanish Grand Prix Lance
Stroll 18 years , 239 days 3rd 2017 Azerbaijan Grand Prix Sebastian Vettel 21 years , 73 days 1st 2008 Italian Grand Prix Daniil Kvyat 21 years , 91 days 2nd
2015 Hungarian Grand Prix 5 Kevin Magnussen 21 years , 162 days 2nd 2014 Australian Grand Prix 6 Fernando Alonso 21 years , 237 days 3rd 2003 Malaysian Grand
Prix 7 Robert Kubica 21 years , 278 days 3rd 2006 Italian Grand Prix 8 Ralf Schumacher 21 years , 287 days 3rd 1997 Argentine Grand Prix 9 Elio de Angelis 21
years , 307 days 2nd 1980 Brazilian Grand Prix 10 Bruce McLaren 21 years ,
</item 6>

<item 7>
List of Formula One driver records
Pastor Maldonado ( 2012 Spanish Grand Prix ) , Mark Webber ( 2012 Monaco Grand Prix ) , Lewis Hamilton ( 2012 Canadian Grand Prix ) Fewest race wins in World
Championship winning year Mike Hawthorn ( 1958 ) Keke Rosberg ( 1982 ) World Champion with fewest career wins Mike Hawthorn , Phil Hill Most race wins in one
season without becoming World Champion 10 Lewis Hamilton ( 2016 ) Podiums Highest percentage of podium finishes in one season 100 Michael Schumacher , 17 podium
finishes out of 17 races in 2002 Most podiums for the same team 116 Michael Schumacher ( Ferrari ) Longest time between successive podium finishes 2,870 days
Alexander Wurz ( 1997 British Grand Prix -- 2005 San Marino Grand Prix ) Most consecutive podium finishes ( starting from debut ) 9 Lewis Hamilton ( 2007
Australian Grand Prix -- 2007 British Grand Prix ) Most podium finishes before a victory 15 Jean Alesi , Mika Häkkinen ,
</item 7>

<item 8>
Melbourne Cup
2003 -- The first Melbourne Cup Tour was conducted around Australia , and the biggest crowd , of 122,736 , is recorded at Flemington . 2005 -- Makybe Diva
became the only horse so far to win the Melbourne Cup three times . 2008 -- The `` Cup King '' , Bart Cummings , took his 12th win in the Melbourne Cup with
Viewed 2010 - 150th anniversary . Americain becomes the first French - trained horse to win the race , and Gerald Mosse the first French jockey . 2011 - French
based horse Dunaden wins from Red Cadeaux in the closest finish ever . 2012 - The first seven finishers in the race were bred in Ireland . 2013 - Trainer Gai
Waterhouse became the first Australian female trainer to train the winner of the race when Fiorente won . Her father , legendary trainer Tommy J. Smith was also
a Melbourne Cup Winning trainer ( Toparoa in 1955 and Just A Dash in 1981 ) . 2014 - Two horses die due to racing in the 2014 Melbourne Cup .
</item 8>

<item 9>
List of Formula One driver records
00 % Duke Nalon 1950 -- 1954 5 Source : Most consecutive pole positions ( edit ) Driver Poles Races Ayrton Senna 8 1988 Spanish -- 1989 United States Ayrton
Senna 7 1990 Spanish -- 1991 Monaco Alain Prost 1993 South African -- 1993 Canadian Michael Schumacher 2000 Italian -- 2001 Brazilian Lewis Hamilton 2015 Monaco
-- 2015 Italian 6 Niki Lauda 6 1974 Dutch -- 1974 Italian Ayrton Senna 1988 Brazilian -- 1988 Detroit 1989 Belgian -- 1989 Australian Nigel Mansell 1992 South
African -- 1992 Monaco Mika Häkkinen 1999 British -- 1999 Italian Nico Rosberg 2015 Japanese -- 2015 Abu Dhabi Lewis Hamilton 2016 United States -- 2017 Chinese
Source : Most pole positions at the same Grand Prix ( edit ) Driver Poles Grand Prix Seasons Ayrton Senna 8 San Marino Grand Prix 1985 , 1986 , 1987 , 1988 ,
1989 , 1990 ,
</item 9>

<item 10>
List of Formula One driver records
Piquet 1987 Monaco -- 1987 Portuguese Michael Schumacher 2000 -- 2001 2000 Hungarian -- 2001 Brazilian 2004 European -- 2004 Italian Lewis Hamilton 2007 2007
Australian -- 2007 British Nico Rosberg 2015 2015 Australian -- 2015 British 2016 2016 Belgian -- 2016 Abu Dhabi Source : Most consecutive podium finishes from
first race of season ( edit ) Driver Season Consecutive podium finishes Podiums Michael Schumacher 2002 Australian -- Japanese 17 Fernando Alonso 2006 Bahrain
-- Canadian 9 Lewis Hamilton 2007 Australian -- British 2015 Australian -- British Sebastian Vettel 2011 Australian -- British Nico Rosberg 2015 Australian --
British 7 Nico Rosberg 2014 Australian -- Austrian 8 8 Niki Lauda 1976 Brazilian -- Swedish 7 Alain Prost 1988 Brazilian -- French Michael Schumacher 1994
Brazilian -- French Jenson Button 2009 Australian -- Turkish Source needed Youngest Drivers to score a podium finish ( edit ) ( only the first podium finish for
each driver is listed ) Driver Age Place Race Max
</item 10>

<item 11>
List of Formula One driver records
1953 Indianapolis 500 Tony Brooks 1957 British Grand Prix 9 4th race Bob Sweikert 1955 Indianapolis 500 Jacques Villeneuve 1996 European Grand Prix Source :
Most races before first win ( edit ) Start Driver Race 130th race Mark Webber 2009 German Grand Prix 123rd race Rubens Barrichello 2000 German Grand Prix 119th
race Jarno Trulli 2004 Monaco Grand Prix 113th race Jenson Button 2006 Hungarian Grand Prix 5 111th race Nico Rosberg 2012 Chinese Grand Prix 6 110th race
Giancarlo Fisichella 2003 Brazilian Grand Prix 7 96th race Mika Häkkinen 1997 European Grand Prix 8 95th race Thierry Boutsen 1989 Canadian Grand Prix 9 91st
race Jean Alesi 1995 Canadian Grand Prix 10 82nd race Eddie Irvine 1999 Australian Grand Prix Valtteri Bottas 2017 Russian Grand Prix Sources : Most races
without a win ( edit ) Driver Entries Starts Best result Andrea de Cesaris 214 208 2nd Nick
</item 11>

<item 12>
List of Formula One driver records
Mika Häkkinen , Eddie Irvine and Patrick Depailler Most races before first podium 91 Martin Brundle Most second places 43 Michael Schumacher Most third places
39 Kimi Räikkönen Pole position Most pole positions in a debut season 6 Lewis Hamilton ( 2007 ) Fewest pole positions scored in a Championship - winning season
0 Denny Hulme ( 1967 ) Niki Lauda ( 1984 ) Pole positions at most different Grands Prix 23 Lewis Hamilton Pole positions at most different circuits 26 Lewis
Hamilton Longest time between successive pole positions 3,262 days Kimi Räikkönen ( 2008 French Grand Prix -- 2017 Monaco Grand Prix ) Most races before first
pole position 131 Mark Webber Most pole positions without a victory 5 Chris Amon Laps in the lead Most laps led in a season 739 Sebastian Vettel ( 2011 )
Highest percentage of laps led in a season 71.
</item 12>

<item 13>
List of Formula One driver records
3 days Max Verstappen ( 2014 Japanese Grand Prix ) Finishes Most classified finishes 244 Jenson Button Most race finishes 235 Michael Schumacher Most
consecutive classified finishes 41 Nick Heidfeld ( 2007 French Grand Prix -- 2009 Italian Grand Prix ) Most consecutive race finishes 33 Nick Heidfeld ( 2007
Chinese Grand Prix -- 2009 Italian Grand Prix ) Most consecutive finishes from start of career 27 Esteban Ocon ( 2016 Belgian Grand Prix -- 2017 Mexican Grand
Prix ) Most retirements 148 Andrea de Cesaris Most consecutive retirements 22 ( 18 DNF ) Andrea de Cesaris Most retirements in a season 16 ( 14 DNF ) Andrea de
Cesaris ( from 16 races in 1987 ) Longest time between first and last points finishes 7,749 days Michael Schumacher ( 1991 Italian Grand Prix -- 2012 Brazilian
Grand Prix ) Longest time between successive points finishes 2,
</item 13>

<item 14>
List of Formula One driver records
Most career points without being World Champion ( edit ) Driver Points Best WDC finish Felipe Massa 1167 2nd in 2008 Mark Webber 1047.5 3rd in 2010 , 2011 and
2013 Daniel Ricciardo 853 3rd in 2014 and 2016 Valtteri Bottas 756 3rd in 2017 5 Rubens Barrichello 658 2nd in 2002 and 2004 6 David Coulthard 535 2nd in 2001 7
Sergio Pérez 467 7th in 2016 and 2017 8 Max Verstappen 439 5th in 2016 9 Nico Hülkenberg 427 9th in 2014 and 2016 10 Gerhard Berger 385 3rd in 1988 and 1994
Source needed World Champions with fewest career points ( edit ) Driver Points World Champion year ( s ) Phil Hill 98 1961 Jochen Rindt 109 1970 Nino Farina
127.33 1950 Mike Hawthorn 127.
</item 14>

<item 15>
Melbourne Cup
1938 1939 1940 1941 1942 1943 1944 1945 1946 1947 1948 1949 1950 1951 1952 1953 1954 1955 1956 1957 1958 1959 1960 1961 1962 1963 1964 1965 1966 1967 1968 1969
1970 1971 1972 1973 1976 1977 1978 1979 1980 1981 1982 1984 1985 1986 2017 List of winners Detailed list of placings ( since 1998 ) Events in the Melbourne City
Centre Note : this includes events held in the Melbourne City Centre and its immediate surrounds , not the Greater Melbourne metropolitan area Summer All :
Summer Fun in the City of Melbourne December : Australian Dancesport Championships Boxing Day Test Carols by Candlelight Myer Christmas Parade January :
Australian Open Midsumma Festival Melbourne International Boat Show One Day International Cricket February : St Kilda Festival Herald Sun Tour White Night
festivals Autumn March : Australian Grand Prix Coates Hire Melbourne 400
</item 15>

<item 16>
List of Formula One driver records
16 days Ret 1950 Italian Grand Prix 9 Louis Rosier 50 years , 274 days 5th 1956 German Grand Prix 10 Rudolf Schoeller 50 years , 98 days Ret 1952 German Grand
Prix Source : Most consecutive race starts ( edit ) Most consecutive races that the driver entered and actually started . Driver Consecutive starts Races Lewis
Hamilton 211 2007 Australian -- 2018 Chinese ( ongoing ) Nico Rosberg 206 2006 Bahrain -- 2016 Abu Dhabi Riccardo Patrese 187 1982 Belgian -- 1993 Australian
Jenson Button 179 2005 French -- 2015 Chinese 5 Fernando Alonso 176 2005 French -- 2014 Abu Dhabi 6 David Coulthard 175 1995 Brazilian -- 2005 Canadian 7 Rubens
Barrichello 167 2002 German -- 2011 Brazilian 8 Alain Prost 160 1981 USA West -- 1991 Brazilian 9 Sebastian Vettel 159 2007 Hungarian -- 2016 Australian 10 Mark
Webber 157 2005 French -- 2013 Brazilian Source : Most races with a single constructor (
</item 16>

<item 17>
List of Formula One driver records
Graham Hill ( 1962 Dutch Grand Prix ) , Bruce McLaren ( 1962 Monaco Grand Prix ) , Jim Clark ( 1962 Belgian Grand Prix ) , Dan Gurney ( 1962 French Grand Prix )
Riccardo Patrese ( 1982 Monaco Grand Prix ) , John Watson ( 1982 Detroit Grand Prix ) , Nelson Piquet ( 1982 Canadian Grand Prix ) , Didier Pironi ( 1982 Dutch
Grand Prix ) , Niki Lauda ( 1982 British Grand Prix ) , René Arnoux ( 1982 French Grand Prix ) , Patrick Tambay ( 1982 German Grand Prix ) , Elio de Angelis (
1982 Austrian Grand Prix ) , Keke Rosberg ( 1982 Swiss Grand Prix ) Most different race winners in consecutive races ( starting from first race of the season )
7 ( 2012 ) Jenson Button ( 2012 Australian Grand Prix ) , Fernando Alonso ( 2012 Malaysian Grand Prix ) , Nico Rosberg ( 2012 Chinese Grand Prix ) , Sebastian
Vettel ( 2012 Bahrain Grand Prix ) , Pastor Maldonado ( 2012 Spanish Grand Prix ) ,
</item 17>

<item 18>
List of Formula One driver records
2009 -- 2011 81 80 6th 10 Marcus Ericsson 2014 -- 2018 79 79 8th Source : Most career podiums without a win ( edit ) Driver Entries Starts Podiums Nick Heidfeld
185 183 13 Stefan Johansson 103 79 12 Chris Amon 108 97 11 Romain Grosjean 127 125 10 5 Martin Brundle 165 158 9 Eddie Cheever 143 132 Jean Behra 53 52 8 Luigi
Villoresi 34 31 8 9 Sergio Pérez 140 137 7 10 Andrea de Cesaris 214 208 5 Source : Most career podiums without a World Championship ( edit ) Driver Seasons
Starts Wins Podiums Rubens Barrichello 1993 -- 2011 326 11 68 David Coulthard 1994 -- 2008 247 13 62 Gerhard Berger 1984 -- 1997 210 10 48 Carlos Reutemann 1972
-- 1982 146 12 45 5 Mark Webber 2002
</item 18>

<item 19>
List of Formula One driver records
33 Nico Rosberg 206 1594.5 7.74 Valtteri Bottas 100 756 7.56 5 Max Verstappen 63 439 6.97 6 Daniel Ricciardo 132 853 6.46 7 Fernando Alonso 294 1871 6.36 8
George Amick 6 6.00 9 Kimi Räikkönen 274 1595 5.82 10 Juan Manuel Fangio 51 277.64 5.44 Source : Highest percentage of races finished in the points ( at least
15 entries ) ( edit ) Driver Entries Points finishes Percentage Lewis Hamilton 211 175 7001829400000000000 ♠ 82.94 % Juan Manuel Fangio 52 43
7001826900000000000 ♠ 82.69 % Sebastian Vettel 202 162 7001802000000000000 ♠ 80.20 % Nino Farina 34 25 7001735300000000000 ♠ 73.
</item 19>

<item 20>
List of Formula One driver records
positions Youngest Oldest Most races without Fastest laps Total Percentage In one season Highest percentage in one season Youngest Oldest Most at the same GP
Podium finishes Total Percentage In one season Consecutive Consecutive from first race of season Youngest Oldest Most career starts without a podium Most career
podiums without a win Most career podiums without a World Championship Most races before scoring a podium finish Points Career points Total races finished in
the points Consecutive races finished in the points Highest average points per race started Highest percentage of races finished in the points Most in one
season Youngest Oldest Most points without a win Most without being World Champion World Champions with fewest career points Most races before scoring points
Most races without scoring points Race leaders Every lap , total For at least one lap , total Youngest Most laps Longest distance Most laps without a win Most
consecutive laps in the lead Multiple driver records Pole and win in same race Most wins from pole position in a season Pole , win and fastest lap in same race
Pole , win , fastest lap ,
</item 20>
=== END ITEM id=856f8b4f007d0a24 ===

=== ITEM id=ee1a0a1655813bc9 ===
Gold sentences and facts:
Sentence 0: A cover of the song by Stacey Markus is used at the end of episode nine ( `` The Invitation '' ) of the 2015 Netflix original series Grace and Frankie , starring Jane Fonda and Lily Tomlin .
  Fact 0.0: A cover of a song by Stacey Markus is used at the end of episode nine, 'The Invitation', of Grace and Frankie.
  Fact 0.1: Grace and Frankie is a 2015 Netflix original series.
  Fact 0.2: Grace and Frankie stars Jane Fonda.
  Fact 0.3: Grace and Frankie stars Lily Tomlin.

Retrieved items:
<item 1>
Let My Love Open the Door
Songfacts.com . Jump up ^ `` Pete Townshend UK charts '' . Official Charts . Jump up ^ `` Pete Townshend US charts '' . Billboard . Jump up ^ Joel Whitburn 's
Top Pop Singles 1955 - 1990 - ISBN 0 - 89820 - 089 - X Jump up ^ Collectionscanada.gc.ca Archived 2016 - 04 - 25 at the Wayback Machine . Jump up ^
Musicoutfitters.com Jump up ^ `` The Covers EP : Various artists : MP3 Downloads '' . Amazon.com . Retrieved 2016 - 10 - 16 . Jump up ^ `` Help us open the door
to better cancer care # LetMyLoveOpenTheDoor '' . Firstcitizens.com . Retrieved 2016 - 10 - 16 . Jump up ^ `` Walmart TV Commercial , ' Christmas Like a Rock
Star ' Song by Pete Townshend '' . Ispot.tv . Retrieved December 6 , 2017 . Jump up ^ `` Leathal Weapon ( TV series ) `` Fools Rush '' Soundtracks ( 2017 ) `` .
</item 1>

<item 2>
The Glory of Love (song)
The Glory of Love ( song ) - wikipedia The Glory of Love ( song ) Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( December 2015 ) ( Learn how and
when to remove this template message ) For the song by Peter Cetera , see Glory of Love . `` The Glory of Love '' Single by Benny Goodman Released 1936 Format
78 rpm vinyl Recorded 1936 Genre Pop Songwriter ( s ) Billy Hill Benny Goodman singles chronology `` The Glory of Love ' '' ( 1936 ) The Glory of Love'1936 The
Five Keys singles chronology `` The Glory of Love ' '' ( 1951 ) The Glory of Love'1951 `` Yes Sir , That 's My Baby '' ( 1952 ) Yes Sir , That 's My Baby1952 ``
The Glory of Love '' is a song written by Billy Hill , recorded by Benny Goodman in 1936 , whose version was a number one pop hit .
</item 2>

<item 3>
Total Eclipse of the Heart
Hero '' Hide Your Heart `` Hide Your Heart '' `` Do n't Turn Around '' `` Save Up All Your Tears '' `` To Love Somebody '' `` The Best '' Bitterblue `` Against
the Wind '' `` Bitterblue '' `` Where Were You '' Angel Heart `` Fools Lullaby '' `` I Cry Myself to Sleep at Night '' Silhouette in Red `` You Are So Beautiful
'' Free Spirit `` You 're the One '' `` Making Love Out of Nothing at All '' `` Bridge over Troubled Water '' `` Two Out of Three Ai n't Bad '' All in One Voice
`` Angel of the Morning '' `` I Put a Spell on You '' `` The Rose '' `` He 's the King '' `` Silent Night '' Heart Strings `` Human Touch '' `` Everybody Hurts
'' `` Amazed '' `` Against All Odds ( Take a Look at Me Now ) '' `` And I Am Telling You I 'm Not Going '' `` Lean on Me '' `` In My Life '' `` Learning to Fly
'' `` Right Here Waiting '' `` I Still Have n't Found What I 'm Looking For '' `` I Ca n't Make You Love Me '' `` Need Your Love So Bad '' `` It 's Over ''
Simply Believe ``
</item 3>

<item 4>
Summer of '42
He heads to her house , which is eerily quiet . Going in , he discovers a bottle of whiskey , several cigarette butts , and a telegram from the government .
Dorothy 's husband is dead , his plane shot down over France . Dorothy comes out of her bedroom , crying , and Hermie tells her `` I 'm sorry . '' The sense of
empathy triggers her to channel to Hermie some of her loneliness . She turns on the record player and invites Hermie to dance with her . They kiss and embrace ,
tears on both their faces . Without speaking , and to the sound only of the waves , they move to the bedroom , where she draws him into bed and gently makes
love with him . Afterward , withdrawing again into her world of hurt , Dorothy retires to the porch , leaving Hermie alone in her bedroom . He approaches her on
the porch , where she can only quietly say `` Good night , Hermie . '' He leaves , his last image of Dorothy being of her leaning against the railing , as she
smokes a cigarette and stares into the night sky .
</item 4>

<item 5>
Catch Me If You Can
James Brolin as Jack Barnes , an associate of Frank , Sr. at the New Rochelle , New York Rotary Club . Barnes later carries on an affair with Paula , leading to
the divorce of Frank Jr. 's parents . Nancy Lenehan as Carol Strong , Brenda 's mother and Roger 's wife . When thinking that Frank , Jr. is a doctor , lawyer
and Lutheran , she is highly ecstatic for her daughter 's marriage . Brian Howe , Frank John Hughes and Chris Ellis portray FBI agents . Jennifer Garner cameos
as a call girl . Ellen Pompeo , Elizabeth Banks , and Kaitlin Doubleday have supporting roles . The real Frank Abagnale appears in a cameo as a French police
officer arresting his character . Production ( edit ) Development ( edit ) Frank Abagnale sold the film rights to his autobiography in 1980 . Executive Producer
Michel Shane purchased the film rights in 1990 , for Paramount Pictures . By December 1997 , Barry Kemp purchased the film rights from Shane , bringing the
project to DreamWorks , with Jeff Nathanson writing the script .
</item 5>

<item 6>
Let My Love Open the Door
A cover of the song by Stacey Markus is used at the end of episode nine ( `` The Invitation '' ) of the 2015 Netflix original series Grace and Frankie ,
starring Jane Fonda and Lily Tomlin . The song is featured in a Walmart Christmas holiday television commercial which started airing in early December 2017 .
Lethal Weapon ( TV series ) , season 2 , episode 9 `` Fools Rush In '' play the song performed by `` Rogue wave '' ( 2017 ) . References ( edit ) Jump up ^
Unterberger , Richie ( 2012 - 06 - 14 ) . `` Let My Love Open the Door '' . Rolling Stone . Retrieved 2016 - 10 - 16 . Jump up ^ `` Pete Townshend , ' Empty
Glass ' 100 Best Albums of the Eighties '' . Rolling Stone . 1989 - 11 - 16 . Retrieved 2016 - 10 - 16 . ^ Jump up to : Bac-lac.gc.ca ^ Jump up to : `` Let My
Love Open the Door '' . Songfacts.com .
</item 6>

<item 7>
Let My Love Open the Door
Billboard Hot 100 59 U.S. Cashbox 92 Personnel ( edit ) Pete Townshend : vocals , guitars , synths John `` Rabbit '' Bundrick : `` straight '' keyboards Simon
Phillips : drums Tony Butler : bass guitar Ted Jensen - mastering engineer Covers ( edit ) A version of this song by Luminate appears on The Covers EP . It was
also covered by M. Ward ( for the 2005 Starbucks compilation album , Sweetheart 2005 : Love Songs ) Christian rock group Audio Adrenaline covered this song on
their 1999 album Underdog . Natalie Imbruglia covered the song on her album Male released in 2015 . Great Big Sea covered the song on their 2012 album XX .
Roger Daltrey covered the song in 2015 for a campaign involving Teen Cancer America and First Citizens Bank . A full version was released in February 2016 ,
with all proceeds going to Teen Cancer America . The group Rogue Wave also covered it in `` Cover me '' released in 2017 .
</item 7>

<item 8>
Let My Love Open the Door
at 22 : 30 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 8>

<item 9>
Let My Love Open the Door
The group Rogue Wave also covered it in `` Cover me '' released in 2017 . List of films , TV shows , and other media featuring the track ( edit ) The song has
been used frequently in film , most notably the comedy genre , often as trailer music for movies such as Jerry Maguire and How Do You Know , and then as end
credit song for Mr. Deeds in 2002 ; Jersey Girl and Along Came Polly , both in 2004 . It was featured in the following films and TV series : Look Who 's Talking
( 1989 ) Grosse Pointe Blank as `` E. Cola Mix '' ( 1997 ) Mr.
</item 9>

<item 10>
Let My Love Open the Door
Happy Birthday I Am With Love O ' Parvardigar Live albums Deep End Live ! ( w / Deep End ) A Benefit for Maryville Academy Live : The Empire Live : Sadler 's
Wells Live : The Fillmore The Oceanic Concerts ( w / Raphael Rudd ) Live : La Jolla Playhouse 2001 Pete Townshend Live BAM 1993 Live : Brixton Academy ' 85
Compilations Scoop Another Scoop The Best of Pete Townshend Scoop 3 Scooped Lifehouse Chronicles Lifehouse Elements Anthology Truancy : The Very Best of Pete
Townshend Singles `` Let My Love Open the Door '' `` Rough Boys '' `` A Little Is Enough '' `` Keep on Working '' `` Face Dances , Pt. 2 '' `` Face the Face ''
`` Give Blood '' `` English Boy '' Other Songs `` Parvardigar '' `` Somebody Saved Me '' `` Slit Skirts '' `` White City Fighting '' `` Fire '' DVDs Lifehouse (
video ) Live In New York Feat .
</item 10>

<item 11>
Let My Love Open the Door
Chris Thomas Pete Townshend UK singles chronology `` Rough Boys '' ( 1980 ) `` Let My Love Open the Door '' ( 1980 ) `` Keep on Working '' ( 1980 ) `` Rough
Boys '' ( 1980 ) `` Let My Love Open the Door '' ( 1980 ) `` Keep on Working '' ( 1980 ) Pete Townshend US singles chronology `` Keep Me Turning '' ( 1977 ) (
with Ronnie Lane ) Keep Me Turning1977 `` Let My Love Open the Door '' ( 1980 ) Let My Love Open the Door1980 `` A Little Is Enough '' ( 1980 ) A Little Is
Enough 1980 `` Let My Love Open the Door '' is a song written and performed by Pete Townshend from his 1980 album Empty Glass . It reached the top ten in the
United States in that same year , reaching number nine . It reached number five in Canada .
</item 11>

<item 12>
Let My Love Open the Door
Let My Love Open the Door - wikipedia Let My Love Open the Door Jump to : navigation , search `` Let My Love Open the Door '' Single by Pete Townshend from the
album Empty Glass B - side `` Greyhound Girl '' Released June 4 , 1980 ( US ) Format 7 '' Recorded March 1980 Genre Art rock , new wave Length 2 : 44 Label Atco
Records Songwriter ( s ) Pete Townshend Producer ( s ) Pete Townshend ,
</item 12>

<item 13>
Total Eclipse of the Heart
You Love Me '' `` Need Your Love So Bad '' `` It 's Over '' Simply Believe `` Si demain .
</item 13>

<item 14>
Let My Love Open the Door
Deeds ( 2002 ) Jersey Girl as `` E. Cola Mix '' ( 2004 ) Along Came Polly ( 2004 ) Click ( in trailers ) ( 2006 ) Dan in Real Life ( 2007 ) Doctors ( soap opera
) , season 11 , episode 106 ( 2009 ) Old Dogs ( 2009 ) How Do You Know ( in trailers ) ( 2010 ) Take Me Home Tonight as `` E. Cola Mix '' ( 2011 ) Red Dog (
2011 ) Hit and Run ( 2012 ) The Newsroom ( 2012 ) - cover by Luminate used in the second season finale , `` Election Night , Part II '' ( September 15 , 2013 )
Californication , season 7 , episode 1 ( April 13 , 2014 ) The Goldbergs , season 1 `` Why 're You Hitting Yourself ? '' ( 2013 ) the `` E. Cola Mix '' played
at end before credits . Also played in Season 4 , Episode 15 `` So Swayze It 's Crazy '' ( 2017 ) .
</item 14>

<item 15>
Let My Love Open the Door
It reached number five in Canada . Contents ( hide ) 1 Background 2 Chart performance 2.1 Weekly charts 2.2 Year - end charts 3 Personnel 4 Covers 5 List of
Films , TV Shows , and Other Media featuring the track 6 References 7 External links Background ( edit ) Although Townshend is a devotee to the religious guru
Meher Baba , he claimed in the liner notes of his Anthology CD that `` Jesus sings '' on the track . `` Let My Love Open the Door '' was released as the second
single from Empty Glass in Britain , where it was backed with the non-album tracks `` Classified '' and `` Greyhound Girl . '' The song was a minor British hit
, reaching # 46 . The song saw more success when it was released as the debut single from Empty Glass in America , where the song reached # 9 . It was Pete
Townshend 's only solo top 10 hit on the Billboard Hot 100 , but The Who 's song `` I Can See For Miles , '' which was written by Townshend , reached the same
position on the chart 13 years earlier .
</item 15>

<item 16>
Total Eclipse of the Heart
`` Need Your Love So Bad '' `` It 's Over '' Simply Believe `` Si demain . ( Turn Around ) '' `` Si tout s'arrête ( It 's a Heartache ) `` Darlin ' '' Wings ``
Louise '' Rocks and Honey `` This Is Gonna Hurt '' `` Believe in Me '' `` What You Need from Me '' `` Love Is the Knife '' `` Mom '' Collaborations `` A Rockin
' Good Way ( to Mess Around and Fall in Love ) '' `` Islands '' `` Vergiß Es ( Forget It ) '' `` Amour Éternel ( Eternal Flame ) '' `` Love 's Holding On ''
Other songs `` Sayonara Tokyo '' `` Here She Comes '' `` The Desert Is in Your Heart '' `` I Do n't Know How to Love Him '' Westlife Nicky Byrne Kian Egan Mark
Feehily Shane Filan Brian McFadden Albums Studio albums Westlife Coast to Coast World of Our Own Turnaround Allow Us to Be Frank Face to Face The Love Album
Back Home Where We Are Gravity Compilations Unbreakable : The Greatest Hits Volume 1 Greatest Hits Videos Video albums The Karaoke Collection Concert DVD Where
We Are Tour : Live from the O2 Concert tours Where Dreams Come True Tour World of Our Own Tour Unbreakable Tour Turnaround Tour No.
</item 16>

<item 17>
Let My Love Open the Door
Imdb.com. 2017 - 05 - 12 . Retrieved 2018 - 03 - 30 . External links ( edit ) Lyrics of this song at MetroLyrics ( hide ) Pete Townshend Discography Studio
albums Who Came First Rough Mix ( w / Ronnie Lane ) Empty Glass All the Best Cowboys Have Chinese Eyes White City : A Novel The Iron Man : A Musical
Psychoderelict Classic Quadrophenia Meher Baba tribute albums ( w / Ronnie Lane et al . ) Happy Birthday I Am With Love O ' Parvardigar Live albums Deep End
Live !
</item 17>

<item 18>
Let My Love Open the Door
Initially , Townshend 's manager despised the track due to it `` not sounding like Townshend , '' and wanted it to be removed from Empty Glass . However , upon
the song 's chart success , his manager called to apologize . Despite the song 's critical and commercial success , Pete Townshend did not consider it one of
his best songs . He told Rolling Stone in an interview that `` Let My Love Open the Door '' was `` just a ditty , '' also claiming that he preferred his minor
US hit `` A Little Is Enough '' from the same album . In 1996 , Townshend released a new version of the song , called `` the E. Cola mix '' , turning the song
into a ballad . This version appeared in different television shows and film soundtracks . Chart performance ( edit ) Weekly charts ( edit ) Chart ( 1980 ) Peak
position Canada RPM 100 5 UK Singles Chart 46 U.S. Billboard Hot 100 9 U.S. Cash Box Top 100 11 Year - end charts ( edit ) Chart ( 1980 ) Rank Canada 35 U.S.
</item 18>

<item 19>
Catch Me If You Can
While playing Dr. Frank Conners , he falls in love with Brenda . While asking her father 's permission to marry her , he admits the truth about himself and asks
for help with the Louisiana State Bar exam . Carl tracks him to his engagement party and Frank is able to sneak out a bedroom window minutes before Carl bursts
in . Before leaving , Frank makes Brenda promise to meet him in Miami two days later so they can elope . Frank sees her waiting for him two days later , but
also notices plainclothes agents waiting to arrest him ; realizing he has been set up , he escapes on a flight to Europe . Seven months later , Carl shows his
boss that Frank has been forging checks all over western Europe and asks permission to go to Europe to look for him . When his boss refuses , Carl brings Frank
's checks to printing professionals who claim that the checks were printed in France . From an interview with Frank 's mother , Carl remembers that she was
actually born in Montrichard , France . He goes there and locates Frank , and tells him that the French police will kill him if he does not go with Carl quietly
.
</item 19>

<item 20>
Let My Love Open the Door
Psychoderelict O Parvardigar Related articles Songs Songs Written Albums Peter Meaden The Who Deep End Tommy ( film ) The Who 's Tommy Tommy ( EP ) Tommy (
soundtrack ) The Boy Who Heard Music Quadrophenia ( musical ) Quadrophenia ( film ) Quadrophenia ( soundtrack ) The Lifehouse Method Horse 's Neck Who I Am Eel
Pie Publishing Eel Pie Studios Double O Cliff Townshend Emma Townshend Simon Townshend The Wick Ashdown House , Oxfordshire The Boathouse , Twickenham Chapel
House , Twickenham Retrieved from `` https://en.wikipedia.org/w/index.php?title=Let_My_Love_Open_the_Door&oldid=838422442 '' Categories : 1980 singles Debut
singles Pete Townshend songs Songs written by Pete Townshend 1980 songs Atco Records singles Song recordings produced by Pete Townshend British new wave songs
Hidden categories : Webarchive template wayback links Music infoboxes with deprecated parameters Articles with hAudio microformats Talk Contents About Wikipedia
Čeština Español Euskara Edit links This page was last edited on 26 April 2018 ,
</item 20>
=== END ITEM id=ee1a0a1655813bc9 ===
