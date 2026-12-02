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

=== ITEM id=10912b72d4c7d6b9 ===
Gold sentences and facts:
Sentence 0:  In 2003, he received the award for his actions during the Battle of Qala-i-Jangi, which took place in late November – early December 2001.
  Fact 0.0: In 2003, a person referred to as "he" received an award for his actions during the Battle of Qala-i-Jangi.
  Fact 0.1: The Battle of Qala-i-Jangi took place in late November to early December 2001.
Sentence 1: The Battle of Qala-i-Jangi (also incorrectly referred to as the "Battle of Mazar-i-Sharif") was a prisoner-of-war camp uprising that took place between November 25 and December 1, 2001, in northern Afghanistan, following the armed intervention by United States-led coalition forces to try to overthrow the Taliban's Islamic Emirate of Afghanistan, which it had accused of harboring al-Qaeda operatives.
  Fact 1.0: The Battle of Qala-i-Jangi is also incorrectly referred to as the "Battle of Mazar-i-Sharif".
  Fact 1.1: The Battle of Qala-i-Jangi was a prisoner-of-war camp uprising.
  Fact 1.2: The Battle of Qala-i-Jangi took place between November 25 and December 1, 2001.
  Fact 1.3: The Battle of Qala-i-Jangi took place in northern Afghanistan.
  Fact 1.4: The Battle of Qala-i-Jangi followed the armed intervention by United States-led coalition forces.
  Fact 1.5: The United States-led coalition forces intervened with armed forces to try to overthrow the Taliban's Islamic Emirate of Afghanistan.
  Fact 1.6: The coalition forces had accused the Taliban's Islamic Emirate of Afghanistan of harboring al-Qaeda operatives.

Retrieved items:
<item 1>
National Intelligence Medal of Achievement
The National Intelligence Medal of Achievement is an award that was presented to members of the United States Intelligence Community, both civilian and
military, to recognize significant acts of service to the community as a whole.

 The National Intelligence Medal of Achievement was replaced with the equivalent National Intelligence Exceptional Achievement Medal, during the restructuring
of the National Intelligence Community Awards (NICA) Program, with the revision of Intelligence Community Directive 655 (National Intelligence Awards Program)
in 2012.
</item 1>

<item 2>
Thomas Merton Award
The Thomas Merton Award has been awarded since 1972 by the Thomas Merton Center for Peace and Social Justice in Pittsburgh, United States.

 It is named after Thomas Merton and is given annually to "national and international individuals struggling for justice."
</item 2>

<item 3>
Battle of Qala-i-Jangi
The Battle of Qala-i-Jangi (also incorrectly referred to as the "Battle of Mazar-i-Sharif") was a prisoner-of-war camp uprising that took place between November
25 and December 1, 2001, in northern Afghanistan, following the armed intervention by United States-led coalition forces to try to overthrow the Taliban's
Islamic Emirate of Afghanistan, which it had accused of harboring al-Qaeda operatives.
</item 3>

<item 4>
The Lion's Game
The Lion's Game is a 2000 novel by American author Nelson DeMille.

 It is the second of DeMille's novels to feature the detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New
York City.

 The 2000 novel The Lion’s Game is the sequel to Plum Island and is followed by the 2004 book Night Fall.

 The book also briefly mentions events from other DeMille novels like "The Charm School" and "The Gold Coast", that aren't strictly part of the Corey-universe.
</item 4>

<item 5>
Combat Terrorist Organization
Combat Terrorist Organization or Autonomous Combat Terrorist Organization (rus.

 Боевая Террористическая Организация) was a Russian radical Neo-Nazi terrorist group based in Saint Petersburg from 9 August 2003 to 2006.

 It was formed by two members of the "Mad Crowd" skinhead organization, Dmitriy Borovikov and Voevodin Alexey.
</item 5>

<item 6>
Operation Barras
Operation Barras was a British Army operation that took place in Sierra Leone on 10 September 2000, during the late stages of that nation's civil war.

 The operation aimed to release five British soldiers of the Royal Irish Regiment who had been held by a militia group known as the "West Side Boys".

 The soldiers were part of a patrol that was returning from a visit to Jordanian peacekeepers attached to the United Nations Mission in Sierra Leone (UNAMSIL)
at Masiaka on 25 August 2000 when they turned off the main road and down a track towards the village of Magbeni.

 There the patrol was overwhelmed by a large number of heavily armed rebels, taken prisoner, and transported to Gberi Bana on the opposite side of Rokel Creek.
</item 6>

<item 7>
The Great War for Civilisation
The Great War for Civilisation: The Conquest of the Middle East is a book published in 2005 by the award-winning English journalist Robert Fisk.

 The book is a compilation of many of the articles Fisk wrote when he was serving as a correspondent in the Middle East for "The Times" and "The Independent".

 The book revolves around several key themes regarding the history of the modern Middle East: the Arab-Israeli conflict, the Soviet invasion of Afghanistan, the
Persian Gulf War as well as the 2003 Iraq War (United States invasion of Iraq) as well as other regional conflicts such as the Armenian Genocide and the
Algerian Civil War.

 The "Great War for Civilisation" is the second book Fisk has written about the Middle East with the first one, "Pity the Nation", (Nation Books, 2002) being
about the Lebanese Civil War.
</item 7>

<item 8>
Mark E. Mitchell
Mark E. Mitchell is the current Acting Assistant Secretary of Defense for Special Operations and Low-Intensity Conflict of the United States Department of
Defense.

 A retired Colonel, Mitchell was the first member of the United States Army to be awarded the Distinguished Service Cross during the War in Afghanistan and was
the first to receive the award since the Vietnam War.

 In 2003, he received the award for his actions during the Battle of Qala-i-Jangi, which took place in late November – early December 2001.
</item 8>

<item 9>
The Panther (novel)
The Panther is a 2012 novel by American author Nelson DeMille.

 It is the sixth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to "The Lion".

 The Panther is followed by DeMille’s 2015 novel, "Radiant Angel".

 Also featured in this novel is DeMille’s other fictional character, Paul Brenner, who appears in The General's Daughter and Up Country.
</item 9>

<item 10>
The Lion (2010 novel)
The Lion is a 2010 novel by American author Nelson DeMille.

 It is the fifth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to "Wild Fire".

 The Lion is followed by DeMille’s 2012 novel, "The Panther".
</item 10>

<item 11>
Soldiers of Egypt
Soldiers of Egypt (Ajnad Misr in Arabic) is an active Salafist Islamist militant group that has been operating near Cairo, Egypt.

 The groups was founded by Humam Muhammed in 2013, after he split away from the Ansar Bait al-Maqdis militant group.

 The group claims that its attacks are "retribution" for the August 2013 Rabaa Massacre; notably, the group targets only security forces.

 It has warned civilians of the presence of bombs that it has placed.

 The Cairo Court for Urgent Matters declared the group a terrorist group on 22 May 2014.

 It has been a Proscribed Organisation in the United Kingdom under the Terrorism Act 2000 since November 2014.

 The United States Department of State designated it a terrorist organization on 18 December 2014.
</item 11>

<item 12>
Enemy Combatant (book)
Enemy Combatant is a memoir by British Muslim, Moazzam Begg, co-written by Victoria Brittain, former Associate Foreign Editor for "The Guardian", about Begg's
detention by the government of the United States of America in Bagram Detention Facility and at Camp Echo, Guantanamo Bay and his life prior to that detention.

 It was published in Britain as "Enemy Combatant: A British Muslim's Journey To Guantanamo and Back" (ISBN  ), and in the US as "Enemy Combatant: My
Imprisonment at Guantanamo, Bagram, and Kandahar" (ISBN  ).

 In the US, the foreword was written by David Ignatius of The Washington Post.
</item 12>

<item 13>
The Good Terrorist
The Good Terrorist is a 1985 political novel written by the British novelist Doris Lessing.

 It was first published in September that year by Jonathan Cape in the United Kingdom and by Alfred A. Knopf in the United States.

 The book's protagonist is the naïve drifter Alice, who squats with a group of radicals in London and is drawn into their terrorist activities.
</item 13>

<item 14>
2003 Marriott Hotel bombing
The 2003 Marriott Hotel bombing occurred on 5 August 2003 in Mega Kuningan, South Jakarta, Indonesia.

 A suicide bomber detonated a car bomb outside the lobby of the JW Marriott Hotel, killing twelve people and injuring 150.

 Those killed were mostly Indonesian, with the exception of one Dutch man.

 The hotel was viewed as a Western symbol, and had been used by the United States embassy for various events.

 The hotel was closed for five weeks and reopened to the public on 8 September.
</item 14>

<item 15>
Orlov let
Orlov let ("Eagle's Flight") was the name of an anti-terrorist operation conducted by the Montenegrin police to arrest a group of Albanians who planned
terrorist attacks and an armed conflict in Albanian-inhabited parts of Montenegro.

 The group of 17 people planned operations from 2004 to their arrest on the night of 10/11 September 2006.

 Weapons and explosive material were found in police raids.

 The group's main operative was the destroying of cultural and religious buildings (Orthodox) in Albanian-inhabited territory.

 The group was organised by an Albanian association based in Detroit, and members of the Kosovo Liberation Army, from which they received financial aid and
smuggled arms into Montenegro.

 The group was given a total sentence of 51 years of prison.

 Relations between the state and the Albanian minority strained after the event.
</item 15>

<item 16>
Sayeed Salahudeen
Syed Mohammed Yusuf Shah, popularly known as Syed Salahudeen, is the head of Hizb-ul-Mujahideen, a terrorist group operating in Kashmir, and head of an alliance
of anti-India militant groups, the United Jihad Council, that works to annex the Indian state of Jammu and Kashmir to Pakistan .

 Salahuddin vowed to block any peaceful resolution to the Kashmir conflict, threatened to train more Kashmiri suicide bombers, and vowed to turn the Kashmir
valley “into a graveyard for Indian forces.”

 He is listed on the NIA Most Wanted list.

 On 26 June 2017, he was named as a Specially Designated Global Terrorist by the US Department Of State.

 After being designated as a Global terrorist, he addressed the Pakistani Media at Muzaffarabad’s Centre Press Club, claiming that "The declaration was a joint
move by the US, Israel, and India to express their animosity towards Pakistan."
</item 16>

<item 17>
Wild Fire (novel)
Wild Fire is a 2006 novel by American author, Nelson DeMille.

 It is the fourth of DeMille's novels to feature Detective John Corey, now working as a contractor for the fictional FBI Anti-Terrorist Task Force in New York
City.

 The novel is the sequel to Night Fall and takes place approximately one year later.

 Wild Fire is followed by DeMille’s 2010 novel, The Lion.
</item 17>

<item 18>
Iraultza
Iraultza (Basque for Revolution) was a small Basque militant armed group of leftist tendency.

 Seven of the group would die preparing explosive devices.

 On June 27, 1986, a bomb claimed by Iraultza mangled a young worker called José Miguel Moros Peña in Portugalete.

 The victim would die in Cruces Hospital (Barakaldo) on August 13, 1986.

 The group is also known for being described by the United States Government as "probably [having] committed more bombings against American business interests
than any other European terrorist group".

 Soon after, the group, which had been active for about a decade with small attacks of explosives that never aimed to cause any personal injuries, announced its
dissolution.

 When the group was operational, it is estimated that it had approximately 20 members.
</item 18>

<item 19>
Full Metal Jacket
Full Metal Jacket is a 1987 British-American war film directed and produced by Stanley Kubrick.

 The screenplay by Kubrick, Michael Herr, and Gustav Hasford was based on Hasford's novel "The Short-Timers" (1979).

 Its storyline follows a platoon of U.S. Marines through their training, primarily focusing on two privates, Joker and Pyle, who struggle to get through camp
under their foul-mouthed drill instructor, Gunnery Sergeant Hartman, and the experiences of two of the platoon's Marines in the Tet Offensive during the Vietnam
War.

 The film's title refers to the full metal jacket bullet used by soldiers.

 The film was released in the United States on June 26, 1987.
</item 19>

<item 20>
National Intelligence Reform Medal
The National Intelligence Reform Medal is an award of the United States Intelligence Community's National Intelligence Awards Program that recognizes
extraordinary service in implementing the Intelligence Reform and Terrorism Prevention Act.

 The medal ranks below the National Intelligence Superior Service Medal, but above the National Intelligence Exceptional Achievement Medal.

 Established 23 May 2007 with the creation of the National Intelligence Awards Program, it was retired in November 2010.
</item 20>
=== END ITEM id=10912b72d4c7d6b9 ===

=== ITEM id=bbd47695252180af ===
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
Prior to the discovery of these `` Lomekwian '' tools , the oldest known stone tools had been found at several sites at Gona , Ethiopia , on the sediments of
the paleo - Awash River , which serve to date them . All the tools come from the Busidama Formation , which lies above a disconformity , or missing layer ,
which would have been from 2.9 to 2.7 mya . The oldest sites containing tools are dated to 2.6 -- 2.55 mya . One of the most striking circumstances about these
sites is that they are from the Late Pliocene , where previous to their discovery tools were thought to have evolved only in the Pleistocene . Excavators at the
locality point out that : `` ... the earliest stone tool makers were skilled flintknappers ... The possible reasons behind this seeming abrupt transition from
the absence of stone tools to the presence thereof include ... gaps in the geological record . '' The species who made the Pliocene tools remains unknown .
</item 1>

<item 2>
Stone Age
There is additional evidence that Oldowan , or Mode 1 , tools were utilized in `` percussion technology '' ; that is , they were designed to be gripped at the
blunt end and strike something with the edge , from which use they were given the name of choppers . Modern science has been able to detect mammalian blood
cells on Mode 1 tools at Sterkfontein , Member 5 East , in South Africa . As the blood must have come from a fresh kill , the tool users are likely to have done
the killing and used the tools for butchering . Plant residues bonded to the silicon of some tools confirm the use to chop plants . Although the exact species
authoring the tools remains unknown , Mode 1 tools in Africa were manufactured and used predominantly by Homo habilis . They can not be said to have developed
these tools or to have contributed the tradition to technology . They continued a tradition of yet unknown origin . As chimpanzees sometimes naturally use
percussion to extract or prepare food in the wild , and may use either unmodified stones or stones that they have split , creating an Oldowan tool , the
tradition may well be far older than its current record .
</item 2>

<item 3>
Before Lomekwian tools were discovered, the oldest known stone tools came from Gona, Ethiopia, in sediments of the paleo-Awash River. Found in the Busidama
Formation, above a geological gap dated to 2.9–2.7 million years ago, the tools date to 2.6–2.55 million years ago. Their Late Pliocene age challenged the
belief that tools arose only in the Pleistocene. The makers, who were skilled fl
</item 3>

<item 4>
Stone Age
It is dated 1.53 -- 1.27 mya . The date of the tools therefore probably does not exceed 1.5 mya ; 1.4 is often given as a date . This chronology , which is
definitely later than in Kenya , supports the `` out of Africa '' hypothesis for Acheulean , if not for the Hominans . A Biface ( trihedral ) from Amar Merdeg
at Zagros foothill , Ilam , National Museum of Iran From Southwest Asia , as the Levant is now called , the Acheulean extended itself more slowly eastward ,
arriving at Isampur , India , about 1.2 mya . It does not appear in China and Korea until after 1mya and not at all in Indonesia . There is a discernible
boundary marking the furthest extent of the Acheulean eastward before 1 mya , called the Movius Line , after its proposer , Hallam L. Movius . On the east side
of the line the small flake tradition continues , but the tools are additionally worked Mode 1 , with flaking down the sides .
</item 4>

<item 5>
Stone Age
Starting in the grasslands of the rift , Homo erectus , the predecessor of modern humans , found an ecological niche as a tool - maker and developed a
dependence on it , becoming a `` tool equipped savanna dweller . '' Stone Age in archaeology Beginning of the Stone Age Obsidian projectile point The oldest
indirect evidence found of stone tool use is fossilised animal bones with tool marks ; these are 3.4 million years old and were found in the Lower Awash Valley
in Ethiopia . Archaeological discoveries in Kenya in 2015 , identifying possibly the oldest known evidence of hominin use of tools to date , have indicated that
Kenyanthropus platyops ( a 3.2 to 3.5 - million - year - old Pliocene hominin fossil discovered in Lake Turkana , Kenya in 1999 ) may have been the earliest
tool - users known . The oldest stone tools were excavated from the site of Lomekwi 3 in West Turkana , northwestern Kenya , and date to 3.3 million years old .
</item 5>

<item 6>
Stone Age archaeology studies how tools were made through lithic analysis and experimental replicas, alongside evidence from geology, fossils, pollen, and
scientific dating. Its focus is ultimately the people and societies, not tools alone. Stone tools included chipped flint and chert and ground basalt and
sandstone; people also used wood, bone, shell, and antler. Later, pottery, agriculture, and animal domestication emerged. The period spans cultures associated
with the Upper Paleolithic, Mesolithic
</item 6>

<item 7>
Acheulean Mode 2 tools first appear outside Africa at ‘Ubeidiya, Israel, where Homo occupied the shore of a now-vanished, fluctuating palaeolake for hundreds of
thousands of years. Tools occur in the lake’s first two geological cycles, mainly the fluviatile Fi cycle. Faunal evidence links these layers to Italy’s Ferenta
Faunal Unit, dated 1.6–1.2 million years ago. Bone marks suggest toolmakers scaveng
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
Mode 2 tools are strongly associated with Eurasian H. erectus; Mode 1 links are rarer. Yiron, Israel, has Mode 1 tools dated to 2.4 million years ago—earlier
than known Eurasian erectus—raising the possibility of an earlier migrant or undiscovered early erectus. Pebble tools appeared at Gona, Ethiopia (2.7 mya), and
later across Africa and Asia, including Pakistan and China. A 1.8-m
</item 10>

<item 11>
The earliest known stone tools come from Lomekwi 3, Kenya, dating to 3.3 million years ago; their makers are unknown. Better-known Oldowan tools, named for
Olduvai Gorge in Tanzania, were made by striking river pebbles with a hammerstone. This “core-and-flake” technique produced cores and sharp-edged flakes, though
the terms can vary; splitting a stone in half is called bipolar flaking.
</item 11>

<item 12>
Oldowan (Mode 1) tools were choppers, held at the blunt end and used to strike with an edge. Blood cells found on tools at Sterkfontein suggest their users
killed and butchered fresh prey, while plant residues show they also chopped plants. Although Homo habilis likely made and used many African examples, the
toolmakers’ identity and the tradition’s origins remain uncertain. Chimpanzee use of stones for food processing suggests the tradition may predate the
archaeological record.
</item 12>

<item 13>
Stone Age
106 Jump up ^ Barham & Mitchell 2008 , p. 147 Jump up ^ BBC News , 21 / 05 / 2015 : Oldest stone tools pre-date earliest humans ^ Jump up to : Harmand , Sonia ;
et al. ( 21 May 2015 ) . `` 3.3 - million - year - old stone tools from Lomekwi 3 , West Turkana , Kenya '' . Nature . 521 : 310 -- 315 . PMID 25993961 . doi :
10.1038 / nature14464 . Jump up ^ Rogers & Semaw 2009 , pp. 162 -- 163 Jump up ^ Rogers & Semaw 2009 , p. 155 Jump up ^ As to whether aethiopicus is the genus
Australopithecus or the genus Paranthropus , broken out to include the more robust forms , anthropological opinion is divided and both usages occur in the
professional sources . Jump up ^ Rogers & Semaw 2009 , p. 164 Jump up ^ `` Neolithic Vinca was a metallurgical culture '' . Archaeo News . Reuters.
</item 13>

<item 14>
Stone Age
Today the presence of multiple hominans living contemporaneously near each other for long periods is accepted as proved true ; moreover , by the time the
previously assumed `` earliest '' culture arrived in northern Europe , the rest of Africa and Eurasia had progressed to the Middle and Upper Palaeolithic , so
that across the earth all three were for a time contemporaneous . In any given region there was a progression from Oldowan to Acheulean , Lower to Upper , no
doubt . Acheulean in Africa Main article : Acheulean An Acheulean tool , not worked over the entire surface The end of Oldowan in Africa was brought on by the
appearance of Acheulean , or Mode 2 , stone tools . The earliest known instances are in the 1.7 -- 1.6 mya layer at Kokiselei , West Turkana , Kenya . At
Sterkfontein , South Africa , they are in Member 5 West , 1.7 -- 1.4 mya . The 1.7 is a fairly certain , fairly standard date . Mode 2 is often found in
association with H. erectus .
</item 14>

<item 15>
Mode 2, commonly associated with H. erectus, involved planned manufacture of bifaces: blanks were shaped with hard-hammer percussion, then edges sharpened using
a soft hammer. Acheulean tools are distinguished from Oldowan chiefly by large-flake blanks (>10 cm), though some examples resemble each other. North African
Mode 2 origins remain unclear; the oldest finds, at Morocco’s Thomas Quarry, date to 0.9 million years ago. Evidence from the Nile is scarce,
</item 15>

<item 16>
Stone Age
Similarly there is no evidence that the Mediterranean was passable at Gibraltar or anywhere else to H. erectus or earlier hominans . They might have reached
Italy and Spain along the coasts . In northern Europe pebble tools are found earliest at Happisburgh , United Kingdom , from 0.8 mya . The last traces are from
Kent 's Cavern , dated 0.5 mya . By that time H. erectus is regarded as having been extinct ; however , a more modern version apparently had evolved , Homo
heidelbergensis , who must have inherited the tools . He also explains the last of the Acheulean in Germany at 0.4 mya . In the late 19th and early 20th
centuries archaeologists worked on the assumptions that a succession of Hominans and cultures prevailed , that one replaced another .
</item 16>

<item 17>
The makers of the Pliocene Gona tools are unknown; nearby fossils include several Australopithecus species and possibly Homo habilis. Stone Age societies
transitioned to metalworking at different times, generally between 6000 and 2500 BCE. Copper smelting preceded bronze production, forming the Chalcolithic or
Copper Age; bronze later gave way to iron. Early copper metallurgy is evidenced at Serbian sites around the fifth–sixth millennium BCE. Ötzi carried
</item 17>

<item 18>
Stone Age
Some Oldowan tools are more carefully prepared to form a more regular edge . One distinguishing criterion is the size of the flakes . In contrast to the Oldowan
`` small flake '' tradition , Acheulean is `` large flake : '' `` The primary technological distinction remaining between Oldowan and the Acheulean is the
preference for large flakes ( > 10 cm ) as blanks for making large cutting tools ( handaxes and cleavers ) in the Acheulean . '' `` Large Cutting Tool ( LCT )
'' has become part of the standard terminology as well . In North Africa , the presence of Mode 2 remains a mystery , as the oldest finds are from Thomas Quarry
in Morocco at 0.9 mya . Archaeological attention , however , shifts to the Jordan Rift Valley , an extension of the East African Rift Valley ( the east bank of
the Jordan is slowly sliding northward as East Africa is thrust away from Africa ) . Evidence of use of the Nile Valley is in deficit , but Hominans could
easily have reached the palaeo - Jordan river from Ethiopia along the shores of the Red Sea , one side or the other .
</item 18>

<item 19>
The Acheulean emerged in Southwest Asia around 1.53–1.27 million years ago (often dated to 1.4 mya), later than in Kenya, supporting an African origin for the
technology. It spread east slowly: Isampur, India, by about 1.2 mya; China and Korea after 1 mya; none is known in Indonesia. The Movius Line marks the early
eastern limit, where Mode 1 flake tools continued, though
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
=== END ITEM id=bbd47695252180af ===

=== ITEM id=ab093372f1475b7d ===
Gold sentences and facts:
Sentence 0: As a young woman , Rogue permanently absorbed the superhuman powers and the psyche of Carol Danvers , the original Ms. Marvel . This provided her with superhuman strength , stamina , durability , reflexes , speed and a 7th sense . She was able to repel bullets and fly at sub-sonic speeds , much like Ms. Marvel could . In addition , she possessed an amalgamated mutant human / Kree physiology that rendered her resistant to most toxins and poisons , with the added effect of making her virtually invulnerable .
  Fact 0.0: Rogue, as a young woman, permanently absorbed the superhuman powers of Carol Danvers.
  Fact 0.1: Rogue, as a young woman, permanently absorbed the psyche of Carol Danvers.
  Fact 0.2: Carol Danvers is the original Ms. Marvel.
  Fact 0.3: Rogue's absorption gave Rogue superhuman strength.
  Fact 0.4: Rogue's absorption gave Rogue superhuman stamina.
  Fact 0.5: Rogue's absorption gave Rogue superhuman durability.
  Fact 0.6: Rogue's absorption gave Rogue superhuman reflexes.
  Fact 0.7: Rogue's absorption gave Rogue superhuman speed.
  Fact 0.8: Rogue's absorption gave Rogue a 7th sense.
  Fact 0.9: Rogue was able to repel bullets.
  Fact 0.10: Rogue was able to fly at sub-sonic speeds.
  Fact 0.11: Rogue's ability to fly at sub-sonic speeds was much like Ms. Marvel's.
  Fact 0.12: Rogue possessed an amalgamated mutant human/Kree physiology.
  Fact 0.13: Rogue's amalgamated mutant human/Kree physiology made Rogue resistant to most toxins.
  Fact 0.14: Rogue's amalgamated mutant human/Kree physiology made Rogue resistant to most poisons.
  Fact 0.15: The added effect of Rogue's amalgamated physiology was that Rogue was virtually invulnerable.

Retrieved items:
<item 1>
Rogue (comics)
Her visual cue is often the white streak that runs through her hair . Contents ( hide ) 1 Publication history 2 Fictional character biography 2.1 Early life 2.2
Brotherhood of Evil Mutants 2.3 X-Men 2.4 Return 2.5 X-Treme X-Men team 2.6 Back to the X-Men 2.7 Blood of Apocalypse 2.8 Endangered Species : Rogue 's X-Men
2.9 Messiah Complex 2.10 Being cured 2.11 Utopia 2.12 Nation - X 2.13 Necrosha 2.14 Post-Siege 2.15 Second Coming 2.16 Post `` Age of X '' 2.17 Avengers vs.
X-Men 2.18 Uncanny Avengers 2.19 X-Men ( Volume 4 ) 2.20 AXIS and return to Uncanny Avengers 2.21 All - New , All - Different Marvel 3 Powers and abilities 3.1
Mutant powers 3.2 Fully developed mutant abilities 3.3 Ms.
</item 1>

<item 2>
Rogue (comics)
Through meditation , Rogue learned how to suppress the random manifestations of most of these abilities , but found herself with a new ' default ' state for a
time , where she possessed Wolverine 's claws and healing factor , Cyclops ' optic blasts - requiring her to wear ruby quartz glasses - while also still
retaining her mutant and Ms. Marvel powers . Later , Sage used her own mutant abilities to ' jump - start ' Rogue 's power , giving her the control to manifest
any ability she had ever absorbed , whenever she wished to . It is generally accepted that after regaining her abilities after X-Treme X-Men , she has lost this
ability . Though Z'Cann was a telepath , Rogue never displayed this power ( though she did manifest telepathy , it was with the Phoenix energy form , so it was
most likely an echo of Jean Grey 's powers ) . Powerless ( edit ) For a time Rogue lost all of her powers , including her original mutant ones , after she was
fatally injured in a fight with the mysterious warrior Vargas . During this period , she displayed exceptional fighting skills and agility , though it was said
these were not superhuman in nature .
</item 2>

<item 3>
Rogue (comics)
Marvel fought the transfer process , which Rogue attested to sometime after the incident occurred . Most often this process happens instantly when Rogue touches
someone , but certain extraordinarily powerful beings have proven resistant to Rogue 's power , and she may only share part of their memories and power , as was
the case when Rogue once attempted to absorb power from the alien Magus . However , in the process of doing so she gained an immunity to the Technarch transmode
virus . After coming into contact with the supervillain Pandemic , Rogue 's powers were upgraded for a brief time into an instant death touch . Using her
upgraded powers , Rogue absorbed the Hecatomb and the psyches within it , putting her into a coma . As Rogue is absorbing the total psyche of a person , there
is a risk of a personality overwhelming her and taking control of her body . It has also been shown that even though the memories she has absorbed eventually
fade when a psyche returns to its body , remnants , or `` echoes '' , of the personalities of victims whose memories she has absorbed remain buried in her
subconscious indefinitely , and while there is little to no risk of those personalities overwhelming her like the Ms.
</item 3>

<item 4>
Rogue (comics)
Alliance of Evil Brood Brotherhood of Mutants Children of the Vault Externals Factor Three Fenris Freedom Force Friends of Humanity Gene Nation Hellfire Club
Hellions Horsemen of Apocalypse Humanity 's Last Stand Marauders Mutant Liberation Front Nasty Boys Neo Norman Osborn 's X-Men Phalanx Purifiers Reavers Savage
Land Mutates Sentinels Shadow - X U-Men Weapon X Locations Asteroid M Avalon Crossmore District X / Mutant Town Genosha Graymalkin Industries Limbo Madripoor
Massachusetts Academy Muir Island Providence Savage Land Utopia X-Mansion Equipment Blackbird Cerebro Danger Room Miscellanea Alpha Flight Crimson Dawn Fastball
Special Inhumans vs.
</item 4>

<item 5>
Rogue (comics)
Therefore , Rogue considers her powers to be a curse . For most of her life , she limited her physical contact with others , including her on - off love
interest , Gambit . However , after many years , Rogue finally gained full control over her mutant ability . Hailing from the fictional Caldecott County ,
Mississippi , Rogue is the X-Men's self - described southern belle . A runaway , she was adopted by Mystique of the Brotherhood of Evil Mutants and grew up as a
villain . After Rogue permanently absorbs Ms. Marvel 's psyche and Kree powers , she reforms and turns to the X-Men , fearing for her sanity . Rogue 's real
name and early history were not revealed until nearly 20 years after her introduction . Until the back story provided by Robert Rodi in the ongoing Rogue series
, which began in September 2004 , Rogue 's background was only hinted at . Her name was revealed as Anna Marie , although her surname is still unknown . She has
sometimes adopted the name Raven , which is the first name of her foster mother , Mystique .
</item 5>

<item 6>
Rogue (comics)
When Professor Xavier removes the blocks , her powers are allowed to develop normally . With this new control , Rogue demonstrates the ability to absorb and
collectively utilize all the powers of the New X-Men , in order to defeat a rogue Predator X , with no apparent harm to either them or herself . Her power also
affects aliens , such as when she was transferred to a planet in another dimension by Magik , and one of the aliens involuntarily touches her and she gains the
ability to communicate in their language , along with their knowledge . She later uses a more lethal version of her powers against the Avengers during her fight
with them , even making Falcon and She - Hulk immediately unconscious without any negative feedback on her physical self ( besides She - Hulk 's green skin )
but she can not control the minds of the ones she absorbs . She absorbs their powers and renders them unconscious for a long time . The new twist in Rogue 's
powers consists of prompting her victims of her skin - to - skin contact , for a consent on the process .
</item 6>

<item 7>
Rogue (comics)
She also still possessed a `` fluid genome '' that enabled Sage to use her as a conduit through which to channel the mutant powers of the X-Treme X-Men team in
a fight against Bogan . Sunfire powers ( edit ) In the short - lived volume three of her self - entitield series ( 2004 -- 2005 ) , Rogue absorbed a large
portion of the mutant Sunfire 's solar - absorption based powers . In addition to her own natural mutant abilities Rogue could then project intense heat and
flame , envelop her body in a fiery aura , fly by focusing her power downwards in a tight stream to propel her like a rocket , focus her power inward to
increase her strength ( though not at her Ms. Marvel levels ) , exercise immunity to heat and radiation , and see the infra - red spectrum . Rogue was
eventually purged of these abilities when she came into contact with Hope Summers . Wonder Man powers ( edit ) Rogue currently possesses Wonder Man 's essence ,
including his powers and psyche . Her organic tissues have been permeated with ionic energy , granting her an array of superhuman abilities .
</item 7>

<item 8>
Rogue (comics)
Ms. Marvel powers ( edit ) As a young woman , Rogue permanently absorbed the superhuman powers and the psyche of Carol Danvers , the original Ms. Marvel . This
provided her with superhuman strength , stamina , durability , reflexes , speed and a 7th sense . She was able to repel bullets and fly at sub-sonic speeds ,
much like Ms. Marvel could . In addition , she possessed an amalgamated mutant human / Kree physiology that rendered her resistant to most toxins and poisons ,
with the added effect of making her virtually invulnerable . Rogue on the cover of Rogue vol 3 # 7 ( March 2005 ) ; art by Frank G. D'Armata , Scot Eaton , and
Don Hillsman Rogue also gained a precognitive `` seventh sense '' that enables her to predict an enemy 's move subconsciously during battle . She used this
ability to predict where Nightcrawler would teleport and from which direction Magus of the Technarchy would attack . This ability was not always reliable ,
however , and would randomly and sporadically activate .
</item 8>

<item 9>
Rogue (comics)
She possesses superhuman strength sufficient enough to lift well over 100 tons , as well as some degree of superhuman speed , agility , and reflexes . In
addition , Rogue is virtually invulnerable to damage and is capable of flying at high speeds . Rogue 's eyes glow in darkness and her vision extends somewhat
into the infrared spectrum , allowing her to see in the dark . Her new ionic physiology also grants her a form of immortality , protecting her from age and
disease . Natural skills ( edit ) Rogue has shown a fair knowledge of unarmed combat when in a position where she has to fight in situations where she can not
simply use her powers to knock her foe out . She has also received a degree of training from Professor X to protect herself against even subtle telepathic
attacks , this training allowing her to escape Kobik 's reprogramming of various Avengers and villains to reassemble her teammates against this new threat when
even experienced telepaths like Cable were trapped in the illusion . Rogue 's real name ( edit ) In the Going Rogue arc of her 2004 ongoing series , Rogue 's
real name is finally established as Anna Marie .
</item 9>

<item 10>
Rogue (comics)
The X-Men instruct everyone to stay close to each other and report anything out of the ordinary . Bling goes to check out an old amphitheatre on her own when
Emplate captures her to use as a food source . Unable to enter Emplate 's cross-dimensional base , Rogue absorbs Trance 's astral projection ability to save
Bling . As she investigates his home for clues to Bling 's whereabouts , Rogue was attacked by psychoplasmic ghosts . After fighting them off , she rescues
Bling from Emplate . Rogue also protects the students during an attack by a Predator X herd by absorbing the powers of multiple students . Necrosha ( edit ) In
an attempt to finally achieve godhood , Selene along with her servant Eli Bard , resurrected many of the X-Men's greatest deceased allies and villains under her
control . Among the resurrected is Rogue 's foster mother , Destiny , who attempts to contact Rogue but instead contacts Blindfold . However , Proteus had
possessed Destiny when she came back .
</item 10>

<item 11>
Rogue (comics)
Cub Wolverine X-23 X-Man Shen Xorn Secondary teams Alpha Squadron Excalibur Generation X New Mutants Paragons X-Corporation X-Corps X-Factor X-Force X-Statix
X-Terminators X.S.E. X-Treme Sanctions Executive Xavier 's Security Enforcers Supporting characters Senator Robert Kelly Legion Moira MacTaggert Lilandra
Neramani Villains Apocalypse Arcade Bastion Black Tom Cassidy Graydon Creed Count Nefaria Dark Beast Demon Bear Exodus Trevor Fitzroy Emma Frost Henry Peter
Gyrich Cameron Hodge High Evolutionary Juggernaut Kid Omega Kree Lady Deathstrike Steven Lang Master Mold Mastermind Mesmero Mister Sinister Mojo Moses Magnum
Mystique N'astirh Negasonic Teenage Warhead Nimrod Cassandra Nova Omega Red Onslaught Predator X Proteus Madelyne Pryor Sauron Selene Shadow King Sebastian Shaw
Silver Samurai Spiral Stryfe William Stryker Sublime Sugar Man Terrax Toad Bolivar Trask Lawrence Trask Vulcan X-Cutioner Kuan - Yin Xorn Villain teams Acolytes
Alliance of Evil Brood Brotherhood of Mutants Children of the Vault Externals Factor Three Fenris
</item 11>

<item 12>
Rogue (comics)
This ability was not always reliable , however , and would randomly and sporadically activate . When she possessed Carol Danvers ' psyche , her `` double ''
consciousness made her highly resistant to telepathic probes , even those of Charles Xavier , which was said to have been a byproduct of two minds existing in
one body and / or Carol Danvers ' Kree physiology . The Ms. Marvel psyche was eventually torn out of Rogue in a subsequent issue , and it was destroyed by
Magneto . X-Treme abilities ( edit ) During the Maximum Security miniseries , Rogue absorbed an injured Cadre K girl named Z'Cann . The girl held on longer than
necessary , using her mind control to boost the process and because of this ( perhaps because she had absorbed a fluid Skrull physiology ) Rogue mutated further
, gaining the ability to ' recall ' the powers of anyone she had ever absorbed before , though she could not control when or which of these powers surfaced .
For a short time Rogue also had a Skrull appearance , scanned as though she had Skrull DNA , and had their shapeshifting powers , but these soon faded and she
returned to her normal appearance .
</item 12>

<item 13>
Rogue (comics)
Marvel personality could , they can occasionally make their presences known . Fully developed mutant abilities ( edit ) Following the conclusion of Messiah
Complex , Rogue 's slate was wiped clean . The mutant baby 's touch mysteriously erased all of the previous memories and abilities Rogue had absorbed ,
including those of the Hecatomb . It also cured her of the Strain 88 virus . Rogue 's touch now simply steals the memories and abilities of individuals with
whom she comes in direct skin - to - skin contact . The longer the contact , the longer Rogue retains the absorbed information , powers , and also the abilities
of the individuals she absorbs . She can now control her powers , making her touch lethal -- or non-lethal -- at will . Following the events of X-Men : Legacy ,
Rogue appears to be able to activate her powers at will , as opposed to them being constantly active , as demonstrated when she kisses Gambit without incident .
Her inability to control her powers stemmed from mental blocks within her mind which formed each time she used her abilities , crippling the development of her
powers from their nascent stage . When Professor Xavier removes the blocks , her powers are allowed to develop normally .
</item 13>

<item 14>
Rogue (comics)
She is also depicted as suffering side - effects from the mass terrigenesis , requiring regular injections to stop herself becoming ill or dying . When various
Avengers are brainwashed into civilian lives in the community of Pleasant Hill -- a S.H.I.E.L.D. project to ' reprogram ' supervillains into regular civilians
using fragments of a Cosmic Cube that has since gained sentience -- Rogue 's new identity of Claire sees through the deception thanks to telepathic training
provided by Professor X , allowing her mind to plant various clues that lead her to the rest of the team . Later on , the Red Skull attempts to mount a new
attack on the team , but Deadpool is able to resist the telepathic attack long enough to get Magneto 's old helmet on Rogue so that she can resist the Skull 's
telepathy . Rogue subsequently takes the Skull to a new facility where Beast is able to extract the uniquely Xavier elements from the Skull 's brain , depriving
him of Xavier 's telepathy , while Rogue and Johnny Storm incinerate the brain . Powers and abilities ( edit ) This section relies too much on references to
primary sources .
</item 14>

<item 15>
Rogue (comics)
Powers and abilities ( edit ) This section relies too much on references to primary sources . Please improve this section by adding secondary or tertiary
sources . ( March 2015 ) ( Learn how and when to remove this template message ) This section describes a work or element of fiction in a primarily in - universe
style . Please help rewrite it to explain the fiction more clearly and provide non-fictional perspective . ( March 2015 ) ( Learn how and when to remove this
template message ) Due to the nature of her unique mutant powers , Rogue has had several different abilities over the decades . Mutant powers ( edit ) Cover art
of Rogue vol. 3 , # 3 ( September 2004 ) ; art by Rodolfo Migliari . Rogue possesses the mutant ability to absorb the psyche and abilities of another human
being ( or members of some sapient alien races ) through skin contact . Rogue can absorb the memories , knowledge , talents , personality and physical abilities
( whether superhuman or not ) of the person she touches , as well as occasionally duplicating in herself physical characteristics of her victim .
</item 15>

<item 16>
Rogue (comics)
Z'Cann uses her telepathy to amplify Rogue 's capacity to assimilate memories , causing her powers to mutate . Henceforth , Rogue is able to `` recall ''
previously absorbed powers , but also finds it increasingly difficult to control which powers manifest when , typically possessing Wolverine 's healing factor
and claws , and Cyclops ' optic blasts along with her usual strength . X-Treme X-Men team ( edit ) Rogue was part of the X-Treme X-Men team led by Storm . The
team 's first mission was in search of Destiny 's Diaries ( which prophesied future events ) . During an invasion of Khan ( an alien conqueror from another
dimension ) of the island nation of Madripoor , Rogue requested that Sage use her power of jump - starting abilities to evolve Rogue to a point where she could
control all of the various powers that she has ever imprinted . Sage agreed , and Rogue became a one - woman army , able to use the powers of anyone she had
absorbed in the past all at once . During Khan 's invasion , Rogue was also confronted by Vargas who was said to be `` a new species altogether '' .
</item 16>

<item 17>
Rogue (comics)
1 Howard Mackie Vol. 2 Fiona Avery Vol. 3 Robert Rodi ( # 1 -- 6 ) Tony Bedard ( # 7 -- 12 ) Penciller ( s ) Vol. 1 Mike Wieringo Vol. 2 Aaron Lopresti Vol. 3
Cliff Richards ( # 1 -- 6 ) Karl Moline ( # 7 -- 12 ) Inker ( s ) Vol. 1 Terry Austin Vol. 2 Randy Emberlin Vol. 3 Norm Rapmund ( # 1 -- 6 ) Rogue is a
fictional superhero appearing in American comic books published by Marvel Comics , commonly in association with the X-Men . The character debuted in Avengers
Annual # 10 ( November 1981 ) as a villain , but then soon after she joined the X-Men . Rogue is part of a subspecies of humans called mutants , who are born
with superhuman abilities . Rogue has the involuntary ability to absorb and sometimes also remove the memories , physical strength , and superpowers of anyone
she touches . Therefore , Rogue considers her powers to be a curse .
</item 17>

<item 18>
Rogue (comics)
Sauron Masque Thornn Fatale Random Aurora Post Sabre Sabretooth Fever Pitch Juggernaut Domino Related topics List of Brotherhood of Mutants members X-Men X-Men
Creators : Stan Lee Jack Kirby Original members Professor X Cyclops Iceman Beast Angel Phoenix Later members Anole Ariel Armor Aurora Banshee Bishop Blindfold
Blink Boom - Boom Box Cable Cannonball Chamber Changeling Cipher Cloak and Dagger Colossus Cypher Darwin Dazzler Deadpool Doctor Nemesis Domino Dust Elixir
Fantomex Firestar Forge Frenzy Emma Frost Gambit Gentle Graymalkin Havok Hellion Hepzibah Hope Husk Ink Joseph Jubilee Karma Lady Mastermind Lifeguard Lockheed
Longshot Maggott Magik Magma Magneto Marrow Mercury Mimic Moonstar Mystique Namor Nightcrawler Northstar Omega Sentinel Petra Pixie Polaris Prodigy Psylocke
Revanche Rockslide Rogue Sabretooth Sage Shadowcat Slipstream Spyke Stacy X Storm Rachel Summers Sunfire Sunspot Surge Sway Thunderbird ( John Proudstar )
Thunderbird ( Neal Shaara ) Warlock Warpath Wolf Cub Wolverine X-23 X-Man Shen Xorn Secondary teams Alpha Squadron Excalibur Generation X New
</item 18>

<item 19>
Rogue (comics)
She battles the Avengers using her newly acquired powers . While at the Pentagon , she literally bumps into Carol Danvers , leading into a fight with Storm and
Wolverine of the X-Men . Though Rogue proves more than a match for them , the three of them escape the Pentagon . Later , with Mystique and Destiny , Rogue
attacks Angel and Dazzler , but is overpowered by Dazzler . Rogue develops a grudge against Dazzler for her controllable mutation and her relationship with
Angel of the X-Men . Rogue is defeated by Dazzler a few times before Dazzler is publicly revealed to be a mutant and goes into hiding . Sometime after this ,
Rogue , Mystique and Destiny encountered the half - human , half Dire Wraith entity called Hybrid , with whom the three formed an alliance with against the
Spaceknight , Rom . However , when Rogue seized an opportunity to use her power on him , she experienced both his loneliness and his nobility . This moment had
a profound effect on her and served as a crucial turning point in her life .
</item 19>

<item 20>
Rogue (comics)
Marvel Comics Jump up ^ X-Men : Legacy # 239 ( October 2010 ) . Marvel Comics Jump up ^ Uncanny Avengers # 4 ( April 2013 ) . Marvel Comics Jump up ^ X-Men (
vol. 4 ) # 2 ( June 2013 ) . Marvel Comics Jump up ^ X-Men Forever Alpha ( May 2009 ) . Marvel Comics External links ( edit ) 1980s portal Fictional characters
portal Superhero fiction portal Comics portal Wikimedia Commons has media related to Rogue ( comics ) . Wikiquote has quotations related to : Rogue Rogue at the
Marvel Universe wiki Rogue Shrine Comprehensive appearance list and chronology , etc . Rogue at the Marvel Database Project ( wiki ) New Generation X
UncannyXmen.net Spotlight on Rogue at UncannyXMen.net Rogue at Comic Vine Brotherhood of Mutants Creators Stan Lee Jack Kirby Original members Magneto Toad
Quicksilver Scarlet Witch Mastermind Key members Blob Unus the Untouchable Vanisher Astra Burner Lifter Peeper Shocker Slither Mystique Destiny Avalanche Pyro
Rogue Phantazia Sauron Masque Thornn Fatale Random Aurora Post Sabre Sabretooth
</item 20>
=== END ITEM id=ab093372f1475b7d ===
