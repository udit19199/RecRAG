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

=== ITEM id=558e0f528722b7cc ===
Gold sentences and facts:
Sentence 0: Deadpool 2 is scheduled to be released in the United States on May 18 , 2018 . A sequel , Deadpool 3 , is in development .
  Fact 0.0: Deadpool 2 is scheduled to be released in the United States on May 18, 2018.
  Fact 0.1: A sequel, Deadpool 3, is in development.

Retrieved items:
<item 1>
Deadpool 2
As part of a promotion for the film with beverage company Mike 's Harder , Sister Margaret 's School for Wayward Girls -- the fictional bar featured in the
films -- will be emulated in pop - ups at the Alligator Lounge in New York from April 26 -- 28 and the Slipper Clutch in Los Angeles from May 10 -- 12 . The pop
- ups will respectively serve pizza and chimichangas , traditionally Deadpool 's favorite food , as well as Deadpool - inspired Harder drinks . The campaign
also includes the chance to win a trip to the film 's premiere through Harder , and the Los Angeles pop - up will benefit the nonprofit DTLA Film Festival . Box
office projection Initial box office projections for the film in March 2018 expected it to gross $100 million over its opening weekend in the United States and
Canada , with a final domestic total expected to be lower than that of the first film ( $363 million ) at around $242 million . On April 20 , 2018 , both
Fandango and Regal Cinemas announced that Deadpool 2 was the best pre-selling R - rated film in their respective histories .
</item 1>

<item 2>
Deadpool 2
Josh Brolin emerged as a `` surprise contender '' to play Cable in April , ahead of Shannon and Harbour , and was officially cast in the role . Brolin also
portrays the Marvel Comics character Thanos , in the Marvel Cinematic Universe . Leslie Uggams confirmed that she would be reprising her role of Blind Al from
the first film , while Fox gave the sequel a June 1 , 2018 release date . Noting the release date , Leitch wanted to ensure that the film `` was worthy of a
summer tentpole movie , and we knew we were going to be wedged in between some big films '' , specifically wanting to expand the action and make the general
feeling of the film `` bigger '' than the first one . However , he wanted the film to have the same DNA as the original `` in terms of the tone , and the fun
... I love that challenge '' of combining that with the increased scope . The film uses Deadpool 's fourth wall - breaking to reference this release period ,
with Leitch calling these comments `` definitely fresh and timely when they come up . ''
</item 2>

<item 3>
Deadpool 2
Earlier in August , Reynolds revealed that Rob Delaney was at the film 's set , and Eddie Marsan revealed that he was also on set for a role in the film later
in the month . Filming in Vancouver was expected to last until October 6 , with production on Deadpool 2 being officially completed on October 14 . Discussing
the film 's action , having previously worked as a stunt coordinator , Leitch said that all stunts are `` variations on a theme '' with the same basic elements
, but Deadpool allows you to `` subvert those basics , and there 's an expectation for a classic gag , but oops , maybe you get something else . '' He also felt
that introducing Domino gave the film unique opportunities for action sequences taking advantage of her luck - based abilities , as well as focusing on Deadpool
's healing abilities and trying to use those to create interesting action . Post-production Fox revealed in November that the film was technically untitled at
that point , and not officially known as Deadpool 2 as had been assumed ; the studio was temporarily referring to the film as The Untitled Deadpool Sequel .
</item 3>

<item 4>
Deadpool 2
Officially titling the film Deadpool 2 , the trailer also revealed that Crews was portraying Bedlam ; that Delaney was in the film , portraying Peter ; and that
Bill Skarsgård also had a role . The film 's final trailer , released a month later , confirmed that Lewis Tan would portray Shatterstar , joining Domino ,
Bedlam , and Peter as members of the X-Force in the film . Music Deadpool composer Junkie XL chose not to return for the sequel due to Miller 's departure . In
October 2017 , Tyler Bates was hired to write the score for the film . Release Deadpool 2 is set to be released in the United States on May 18 , 2018 . It was
previously scheduled for release on June 1 of that year . Marketing For the Fox presentation at CineEurope 2017 in June , Reynolds made a video message
featuring himself in costume as Deadpool from the film 's set . The first teaser poster , which pays homage to Norman Rockwell 's 1943 painting Freedom from
Want , was released that November .
</item 4>

<item 5>
Deadpool 2
In May 2017 , Fox was reportedly looking to use a post-credits scene at the end of Deadpool 2 to introduce several other members of X-Force who would go on to
star alongside Reynolds , Brolin , and Beetz in an X-Force film . Casting for the characters -- Sunspot , Feral , and Shatterstar -- would take place over the
coming months , though Reese denied the accuracy of this report . Later , T.J. Miller confirmed that he would return from the first film as Weasel , and
described the sequel as `` even more weaselicious '' than the first . He noted that Reynolds and the writers had `` really put the time in on the script '' to
meet their own expectations for the sequel as well as those of fans . Jack Kesy also joined the cast , as Black Tom Cassidy . In June , Shioli Kutsuna was cast
in a key role for the film . Filming Initial filming had begun by June 17 , 2017 , at Hatley Castle in Victoria , Canada , which is used to portray the
X-Mansion in the X-Men films .
</item 5>

<item 6>
Deadpool 2
Retrieved November 19 , 2016 . Jump up ^ Sneider , Jeff ( October 28 , 2016 ) . `` ' Deadpool 2 ' eyes ' John Wick ' director David Leitch to replace Tim Miller
( Exclusive ) '' . Mashable . Archived from the original on May 24 , 2017 . Retrieved October 28 , 2016 . ^ Jump up to : Grobar , Matt ( January 11 , 2017 ) .
`` ' Deadpool ' Scribes Rhett Reese & Paul Wernick On This Awards Season 's Biggest Surprise Candidate '' . Deadline.com . Archived from the original on May 24
, 2017 . Retrieved May 24 , 2017 . Jump up ^ Goldberg , Matt ( January 13 , 2017 ) . `` ' Deadpool 2 ' Writers on Laying the Foundation for ' X-Force ' '' .
Collider.com . Archived from the original on May 24 , 2017 . Retrieved May 24 , 2017 . Jump up ^ Goldberg , Matt ( January 13 , 2017 ) .
</item 6>

<item 7>
Deadpool 2
The film is directed by David Leitch from a script by Rhett Reese , Paul Wernick , and Ryan Reynolds , with Reynolds starring in the title role alongside Josh
Brolin , Morena Baccarin , Julian Dennison , Zazie Beetz , T.J. Miller , Brianna Hildebrand , Jack Kesy , and Stefan Kapičić . In Deadpool 2 , Deadpool forms
the team X-Force to protect a young mutant from Cable . Plans for a sequel to Deadpool began before that film 's release , and were confirmed in February 2016 .
Though the original creative team of Reynolds , Reese , Wernick , and director Tim Miller were quickly set to return for the second film , Miller left the
project in October 2016 due to creative differences with Reynolds , and was soon replaced by Leitch . An extensive casting search took place to fill the role of
Cable , with Brolin ultimately cast ; the casting of Beetz as Domino was also noteworthy . Filming took place in British Columbia , Canada , from June to
October 2017 . During filming , stunt woman Joi `` SJ '' Harris died in a motorcycle accident .
</item 7>

<item 8>
Deadpool 2
That 's the biggest mandate going ( into ) the second film ... we have to resist the temptation to make it bigger . -- Producer Simon Kinberg on approaching
Deadpool 2 In June 2016 , Kinberg said that a completed draft from Wernick and Rheese was expected `` soon '' , and that they were looking to begin filming the
sequel at the beginning of 2017 . By August , Kyle Chandler was believed to be in the running to portray Cable . Testing of actresses for Domino had also begun
by October , with the shortlist of actresses under consideration including Lizzy Caplan , Mary Elizabeth Winstead , Sienna Miller , Sofia Boutella , Stephanie
Sigman , Sylvia Hoeks , Mackenzie Davis , Ruby Rose , Eve Hewson , and Kelly Rohrbach . The producers were particularly interested in casting a black or Latina
actress in the role . At the end of October , Miller left the film over `` mutual creative differences '' with Reynolds .
</item 8>

<item 9>
Deadpool 2
The pair confirmed that Stefan Kapičić 's Colossus , Brianna Hildebrand 's Negasonic Teenage Warhead , and Karan Soni 's Dopinder would be returning from the
first film to `` make at least an appearance '' , and that the film would not be exploring the details of Cable 's convoluted comic origins . By the next month
, it had been noted that there had been few announcements from Fox regarding the film , and that a release date had not yet been set which was seen as unusual
for sequels to popular films ( often studios `` announce sequels far too soon and with no idea what will happen '' ) , with the issue deemed to be the film 's
script . Reynolds , Reese , and Wernick had been `` bunkered down , working on the script together , trying to cross the finish line and create something
everyone is excited to make '' . At that time , Goddard joined the project to consult on the script . By the beginning of March 2017 , Michael Shannon had been
in the running to portray Cable , but no longer could due to a scheduling conflict .
</item 9>

<item 10>
Deadpool 2
Retrieved June 14 , 2017 . ^ Jump up to : Reynolds , Ryan ( June 26 , 2017 ) . `` Day one . Maximum Effort 2.0 '' . Facebook . Retrieved June 28 , 2017 . Jump
up ^ Freeman , Molly ( July 18 , 2017 ) . `` T.J. Miller Promises Deadpool 2 Is n't a Hangover 2 - Style Sequel '' . Screen Rant . Archived from the original on
July 20 , 2017 . Retrieved July 20 , 2017 . Jump up ^ Couch , Aaron ( July 25 , 2017 ) . `` ' Deadpool 2 ' Star Stefan Kapicic Really Wants to Tell You the Plot
'' . The Hollywood Reporter . Archived from the original on July 25 , 2017 . Retrieved July 26 , 2017 . ^ Jump up to : Patten , Dominic ; Busch , Anita ; Robb ,
David ( August 14 , 2017 ) .
</item 10>

<item 11>
Deadpool 2
Reynolds , a fan of Leitch 's John Wick , said the director `` really understands those Deadpool sensibilities and where we need to take the franchise from here
. '' He added that Leitch `` can make a movie on an ultra tight minimal budget look like it was shot for 10 -- 15 times what it cost . '' Pre-production Reese
and Wernick had completed multiple drafts of the script by January 2017 , saying , `` It 's taken different twists and turns , but it 's really coalescing '' ;
the film was still on track to begin filming that year . The pair felt a responsibility to explore the team X-Force , which includes Deadpool , Cable , and
Domino in the comics , with Reese saying the sequel 's purpose `` is not to set up X-Force ( but ) it will likely set up X-Force . '' He did clarify that though
the film will be `` populated with a lot of characters ... it is still Deadpool 's movie '' .
</item 11>

<item 12>
Deadpool 2
Deadpool 2 - wikipedia Deadpool 2 Jump to : navigation , search Deadpool 2 Teaser poster Directed by David Leitch Produced by Simon Kinberg Ryan Reynolds Lauren
Shuler Donner Written by Rhett Reese Paul Wernick Ryan Reynolds Based on Deadpool by Rob Liefeld Fabian Nicieza Starring Ryan Reynolds Josh Brolin Morena
Baccarin Julian Dennison Zazie Beetz T.J. Miller Brianna Hildebrand Jack Kesy Stefan Kapičić Music by Tyler Bates Cinematography Jonathan Sela Edited by Craig
Alpert Elísabet Ronaldsdóttir Production company Marvel Entertainment The Donners ' Company Genre Films Distributed by 20th Century Fox Release date May 18 ,
2018 ( 2018 - 05 - 18 ) ( United States ) Country United States Language English Deadpool 2 is an upcoming American superhero film based on the Marvel Comics
character Deadpool , distributed by 20th Century Fox . It is intended to be the eleventh installment in the X-Men film series , and a sequel to the 2016 film
Deadpool .
</item 12>

<item 13>
Deadpool 2
By April 26 , opening weekend industry projections had reached upwards of $150 million . Sequel By November 2016 , with development underway on Deadpool 2 , Fox
was also planning Deadpool 3 , which was said to include the team X-Force . With the confirmation that Leitch would direct Deadpool 2 , it was revealed that Fox
was looking for a separate filmmaker to direct Deadpool 3 . In March 2017 , Reese clarified that though Deadpool 2 sets - up the X-Force team , a future film
focused on the team would be separate from Deadpool 3 , `` so I think we 'll be able to take two paths . ( X-Force ) is where we 're launching something bigger
, but then ( Deadpool 3 is ) where we 're contracting and staying personal and small . '' After the proposed acquisition of 21st Century Fox by Disney was
announced in December 2017 , Disney CEO Bob Iger said that Deadpool would be integrated with the Marvel Cinematic Universe under Disney , and that the company
would be willing to make future R - rated Deadpool films `` as long as we let the audiences know what 's coming '' .
</item 13>

<item 14>
Deadpool 2
Also in March , a Twitter account was established for the character Peter and began to be regularly updated with `` tweets '' about his interests , including
photos of the character beekeeping and preparing for his work as part of the X-Force team ( as seen in the film ) . A month later , Fox released the final
trailer for the film , with Mendelson lamenting that it was as `` conventional '' as the previous trailer but finding it understandable that Fox not be seen to
be hiding the film , and ultimately felt that the trailer indicated the film would be `` a pretty solid comic book sequel '' . The group at The Hollywood
Reporter praised the final trailer as well , highlighting its references to X-Men Origins : Wolverine and the DC universe as well as its introduction of Peter .
At the end of April , Leitch stated that alternate versions of jokes that had been cut from the film were included in the trailers , since `` only one can live
in the movie , so we might have snuck a couple in sort of additional materials that people can discover . ''
</item 14>

<item 15>
Deadpool 2
Kapičić described Colossus as one of the most important characters in the film , requiring a more intense process for Kapičić during recording for the character
. He explained that Colossus would continue to try make Deadpool a better person and potential X-Man after doing so in the first film . Leslie Uggams and Karan
Soni return from the first film as Deadpool 's elderly roommate Blind Al and the taxi driver Dopinder , respectively . The X-Force team also includes Terry
Crews as Bedlam , Lewis Tan as Shatterstar , and Rob Delaney as Peter . Shioli Kutsuna , Eddie Marsan , and Bill Skarsgård have been cast in undisclosed roles .
Production Development Producer Simon Kinberg revealed in September 2015 that discussions had begun regarding ideas for a sequel to Deadpool , which was set to
be released in February 2016 . One idea was for the film to introduce the character Cable , who had previously been looked at to appear in the first Deadpool ,
and X-Men : Days of Future Past before that .
</item 15>

<item 16>
Deadpool 2
Retrieved December 16 , 2017 . External links Official website Deadpool 2 on IMDb Deadpool Fabian Nicieza Rob Liefeld Supporting characters Agent X Avengers
Blind Al Bob , Agent of Hydra Sandi Brandenberg Cable Copycat Death Domino Emrys Killebrew Negasonic Teenage Warhead Outlaw Shiklah Siryn Spider - Man Weasel
Wolverine X-Men Antagonists Ajax Black Box Black Swan Black Talon Black Tom Cassidy Bullseye Doctor Bong Dracula Hit - Monkey Flag - Smasher Juggernaut Madcap
Sabretooth Slayback Taskmaster T - Ray Thanos Trapster Typhoid Mary Publications Cable & Deadpool Mrs. Deadpool and the Howling Commandos Wolverine and Deadpool
In other media Deadpool ( video game ) Deadpool ( film ) accolades box office records soundtrack No Good Deed Deadpool 2 Related articles 5 Ronin Gwenpool Mercs
for Money X-Force Deathstroke X-Men in other media Films X-Men X2 X-Men : The Last Stand soundtrack X-Men Origins : Wolverine X-Men : First Class The Wolverine
X-Men : Days of Future Past Deadpool soundtrack X-Men : Apocalypse Logan Deadpool 2 X-Men : Dark Phoenix The New Mutants Development of Gambit Characters
</item 16>

<item 17>
Deadpool 2
In January 2018 , the film 's release was moved up to May 18 , 2018 . A month later , Terry Crews was revealed to have a role in the film , the character
Shatterstar was confirmed to be appearing , and the production returned to Vancouver for six days of reshoots under a new working title , Daisy . While some
reports emerged by mid-March claiming that the reshoots were due to poor audience responses during test screenings of the film , and consisted of sweeping
changes , the film was soon confirmed to be testing better than the original did , up to 98 out of 100 over three different tests ( compared to a maximum score
of 91 during tests of the first film ) . Because of this , the reshoots were adding more of the elements that audiences responded positively to , including
additional material featuring Cable and Domino . By the end of the month , two hours - worth of filming had taken place in Los Angeles for a then - secret cameo
appearance , and the film 's first full trailer was released .
</item 17>

<item 18>
Deadpool 2
Retrieved June 13 , 2017 . ^ Jump up to : Marsan , Eddie ( @ eddiemarsan ) ( August 23 , 2017 ) . `` The kids visited me at work on # Deadpool2. Ryan made them
feel so special . I 'm officially the coolest Dad in the world '' ( Tweet ) . Archived from the original on August 23 , 2017 . Retrieved August 23 , 2017 -- via
Twitter . Jump up ^ Chitwood , Adam ( September 15 , 2015 ) . `` Simon Kinberg on ' Deadpool ' Rough Cut , Sequel Talks , and Cable '' . Collider.com . Archived
from the original on May 24 , 2017 . Retrieved September 18 , 2015 . Jump up ^ Gonzales , Umberto ( February 26 , 2016 ) . `` EXCLUSIVE : Guess WHO Else Is
Coming In The DeadPool Sequel ! '' . Heroic Hollywood . Archived from the original on May 24 , 2017 . Retrieved May 24 , 2017 .
</item 18>

<item 19>
Deadpool 2
During filming , stunt woman Joi `` SJ '' Harris died in a motorcycle accident . Deadpool 2 is scheduled to be released in the United States on May 18 , 2018 .
A sequel , Deadpool 3 , is in development . Contents ( hide ) 1 Premise 2 Cast 3 Production 3.1 Development 3.2 Pre-production 3.3 Filming 3.4 Post-production 4
Music 5 Release 5.1 Marketing 6 Box office projection 7 Sequel 8 References 9 External links Premise Deadpool forms a team of mutants called the X-Force to
protect young mutant Russell from the time - traveling soldier Cable . Cast Ryan Reynolds as Wade Wilson / Deadpool : A wisecracking mercenary with accelerated
healing but severe scarring over his body after undergoing an experimental regenerative mutation . He forms the X-Force , a team of mutants . Josh Brolin as
Nathan Summers / Cable : A time travelling cybernetic mutant soldier , `` in many ways the opposite of Deadpool '' .
</item 19>

<item 20>
Deadpool 2
Principal photography began in Vancouver on June 26 , under the working title Love Machine . Jonathan Sela served as cinematographer for the film . At the end
of June , Reynolds revealed that Julian Dennison had been cast in the film . The next month , T.J. Miller said that he found the sequel to be funnier than the
first film , and that `` it 's not going to be the same movie in a different location ( like The Hangover Part II ) . It 's got different stakes , different
things happen , some pretty tragic , dark shit happens in the first part of the film , in the beginning , and the rest of the film is kind of dealing with that
. '' By then , Kapičić had been working with Leitch on the set , and expected to continue contributing to Colossus through to April 2018 . On August 14 , stunt
woman Joi `` SJ '' Harris died in a motorcycle accident after losing control and crashing into Shaw Tower . Harris , the first African - American female
professional road racer , was working on the film as a stunt performer for the first time and had only joined the production a week before .
</item 20>
=== END ITEM id=558e0f528722b7cc ===

=== ITEM id=f4eeeaf15b5ca3d1 ===
Gold sentences and facts:
Sentence 0: Migene González-Wippler is a Puerto Rican new-age author and a leading expert on the Afro-Caribbean religion of Santería.
  Fact 0.0: Migene González-Wippler is a Puerto Rican.
  Fact 0.1: Migene González-Wippler is a new-age author.
  Fact 0.2: Migene González-Wippler is a leading expert on the Afro-Caribbean religion of Santería.
Sentence 1: Santería, also known as Regla de Ochá, La Regla de Ifá, or Lucumi, is an Afro-American religion of Caribbean origin that developed in the Spanish Empire among West African descendants.
  Fact 1.0: Santería is also known as Regla de Ochá.
  Fact 1.1: Santería is also known as La Regla de Ifá.
  Fact 1.2: Santería is also known as Lucumi.
  Fact 1.3: Santería is an Afro-American religion.
  Fact 1.4: Santería is a religion of Caribbean origin.
  Fact 1.5: Santería developed in the Spanish Empire.
  Fact 1.6: Santería developed among West African descendants.

Retrieved items:
<item 1>
Ethnic religion
In religious studies, ethnic religion (or indigenous religion) is the expression of religion associated with a particular ethnic group.

 Ethnic religions are often distinguished from religions which claim to not be limited in ethnic or national scope, such as Christianity or Islam.

 Ethnic religions do not have to be excluded to independent religions.

 Some localized denominations of global religions are practiced solely by certain ethnic groups, with ethnic groups like the Assyrians following a unique
denominational structure of Christianity known as the Assyrian Church of the East.
</item 1>

<item 2>
Norma Guillard
Norma Guillard Limonta is a Cuban social psychologist and adjunct lecturer at the University of Havana.

 She is a co-founder of Grupo Oremi, a now defunct lesbian discussion group in Cuba.

 Her academic works borders on gender, sexuality, race and identity.

 Guillard is a foundation member of the Cuban branch of La Articulacion Regional de Afrodescendientes de Latinoamerica y el Caribe, a joint regional discussion
group composed of individuals of African descent in Latin America and the Caribbean.
</item 2>

<item 3>
Migene González-Wippler
Migene González-Wippler is a Puerto Rican new-age author and a leading expert on the Afro-Caribbean religion of Santería.

 González-Wippler was born in Puerto Rico and has degrees in psychology and anthropology from the University of Puerto Rico and from Columbia University.

 In addition to her solid background in social sciences she has also worked as a science editor for the Interscience Division of John Wiley, the American
Institute of Physics, and the American Museum of Natural History, and as an English editor for the United Nations in Vienna, where she resided for many years.

 She is a cultural anthropologist and lectures frequently at universities and other educational institutions.

 She also has contributed extensively to the Institute of Puerto Rican Culture's collection, especially when it comes to Santeria and its practices, beliefs and
organization.
</item 3>

<item 4>
Maléku language
The Maléku Jaíka language, also called Guatuso, Watuso-Wétar, and Guetar, is an indigenous language of north central Costa Rica.

 It is a Chibchan language and Votic language spoken by around 300 to 750 indigenous Maléku people.

 This language is considered to be endangered according to The Endangered Languages Project.

 Corobicí is possibly a dialect.
</item 4>

<item 5>
Ovambo people
The Ovambo people, also called Aawambo, Ambo, Aawambo (Ndonga) or Ovawambo (Kwanyama), are a Southern African tribal ethnic group.

 They are the largest ethnic group of Namibia, found in its northern regions and more often called Ovambo.

 They are also found in southern Angolan province of Cunene where the name Ambo is more common.

 The Ovambo consist of a number of kindred Bantu ethnic tribes who inhabit what was formerly called Owamboland.

 Accounting for about fifty percent of the Namibian population, the Ovambo are its largest ethnic group.

 In Angola, they are a minority, accounting for about two percent of the total Angolan population.
</item 5>

<item 6>
Mazahua language
The Mazahua language is an indigenous language of Mexico, spoken in the country's central states by the ethnic group that is widely known as the Mazahua but
calls itself the Hñatho.

 It is a Mesoamerican language and has many of the traits of the Mesoamerican Linguistic Area.

 In 2003, along with some 62 other indigenous languages, it was recognised by a statutory law of Mexico (General Law of Linguistic Rights of the Indigenous
Peoples) as an official language in the Federal District and the other administrative divisions in which it is spoken, and on an equal footing with Spanish.

 The largest concentration of Mazahua is found in the municipality of San Felipe del Progreso, State of México, near Toluca.
</item 6>

<item 7>
Cora language
Cora is an indigenous language of Mexico of the Uto-Aztecan language family.

 It is spoken by the ethnic group that is widely known as the Cora but who refer to themselves as "Naáyarite".

 The Cora inhabit the northern sierra of the Mexican state Nayarit which is named after its indigenous inhabitants.

 Cora is a Mesoamerican language and shows many of the traits defining the Mesoamerican Linguistic Area.

 Under the General Law of Linguistic Rights of the Indigenous Peoples it is recognized as a "national language" along with 62 other indigenous languages and
Spanish which have the same "validity" in Mexico .
</item 7>

<item 8>
Ghegs
The Ghegs or Gegs (Albanian: "Gegët" ) are one of two major ethnic subgroups of Albanians (the other being the Tosks) differentiated by their cultural,
linguistic, social and religious characteristics.

 The Ghegs live in Albania (north of the Shkumbin river), Kosovo, Macedonia and Montenegro.

 The name Gheg is derived from the term initially used by Orthodox population of pre-Ottoman Albania for confessional denotation when referring to their
Catholic neighbors who converted to Catholicism to better resist the Orthodox Serbs.

 The Ghegs speak Gheg Albanian, one of the two main dialects of Albanian language.

 The social organization of the Ghegs was traditionally tribal, with several distinct tribal groups of Ghegs.
</item 8>

<item 9>
Guanche mummies
Guanche mummies are the intentionally desiccated remains of members of the indigenous Guanche people of the Canary Islands.

 The majority of Guanche mummies were made during the eras prior to Spanish settlement of the area in the 15th century.

 The methods of embalming are similar to those that were used by the Ancient Egyptians, though fewer mummies remain from the Guanche due to looting and
desecration.
</item 9>

<item 10>
Lucille Watahomigie
Lucille Watahomigie (born 1945 in Valentine, Arizona) is a Hualapai educator and linguist and native speaker of the Hualapai language.

 After receiving her bachelor's degree in elementary education from Northern Arizona University, she returned to the Hualapai community of Peach Springs and
became a teacher at the Peach Springs School.

 She went on to receive her master's degree at the University of Arizona, where she then worked as a professor for three years before returning to the Hualapai
Nation in 1975 to found the Hualapai bilingual and bicultural education program in response to community demand.

 In 1982, she co-authored the first full reference grammar of her language, "Hualapai Reference Grammar", as well as a dictionary, and was instrumental in
developing a practical orthography for Hualapai.

 In 1987, she founded the American Indian Language Development Institute at the University of Arizona, resulting in the linguistic training of many indigenous
language educators and promoting the development and revitalization of native languages in Arizona and throughout the country.
</item 10>

<item 11>
Santería
Santería, also known as Regla de Ochá, La Regla de Ifá, or Lucumi, is an Afro-American religion of Caribbean origin that developed in the Spanish Empire among
West African descendants.

 "Santeria" is a Spanish word that means the "worship of saints".

 Santería is influenced by and syncretized with Roman Catholicism.

 Its sacred language, a variety of Yoruba, is the Lucumí language.
</item 11>

<item 12>
Awithlaknannai Mosona
It is thought that the Spanish had brought Alquerque to the American Southwest, and Awithlaknannai Mosona may have been an evolution from Alquerque.

 However, in Stewart Culin's 1907 book, the Zunis claim that they had adopted a hunt game from Mexico similar to Catch the Hare and the Fox games of Europe, and
transformed it into Awithlaknannai Mosona.

 In these games, one player has more pieces over the other, however, the other player's piece has more powers.

 The Zuni's equalized the numbers of pieces and their powers, and also may have transformed the board making its length far exceed its width.

 Diagonal lines also replaced orthogonal lines altogether.

 However, the hunt game from Mexico may have used an Alquerque board even though the game mechanics of their new game, Awithlaknannai Mosona, were completely
different.
</item 12>

<item 13>
The entries describe Hawaiian muumuus, formal floral or subdued dresses also popular for maternity wear; Santería, an Afro-Caribbean Yoruba-influenced religion
syncretized with Catholicism; Scanian spit-cake and dialect; and Vanniyar origins and traditional military role. They survey folklore and traditions worldwide:
Scandinavian spirits, selkies, Pukwudgies, Hawaiian Nightmarchers, Okinawan shisa, Taiwanese Ba Jia Jiang, Bulgarian
</item 13>

<item 14>
Achomawi
In anthropology, Achomawi (also Achumawi, Ajumawi and Ahjumawi) are the northerly nine (out of eleven) bands of the Pit River tribe of Native Americans who
lived in what is now northeastern California in the United States.

 These nine autonomous bands (also called "tribelets") of the Pit River Indians spoke various dialects of one common language, and the other two bands spoke
dialects of a related language, called Atsugewi.

 The name "Achomawi" means river dwelling (from ajumma, "river") and the band historically inhabited the Fall River Valley and the Pit River from the south end
of Big Valley Mountains, westerly to Pit River Falls.
</item 14>

<item 15>
Chiguata District
Chiguata is a district located in the Arequipa province, 30 km away from the city of Arequipa, Peru, on the slopes of the volcano Pikchu Pikchu (where at its
summit pre-Inca worshipped remains and artifacts have been found).

 The name "chiguata" comes from the Quechua words "chiri" meaning "cold" and "wata" meaning "year" (cold all year).

 Ancient Chiguata was inhabited by the local natives until the arrival of Spanish influence in charge of the emissary Diego Hernández de Córdova in 1540.

 Soon after, the construction of a small plaza was initiated, and according to the Dominican religious order and local sources, the plaza's "Templo del Espíritu
Santo" ("Sacred Spirit temple") along with its domes and lateral cover was not begun until 1739.

 The design of the temple is quite interesting, with two angels in feathered nightwear and their arms lifted vertically, separated by twelve fringes of
rectangular flowers which add to the whole decoration of the temple.
</item 15>

<item 16>
Awithlaknannai Mosona
Awithlaknannai Mosona is a two-player strategy board game from the Zuni Native American Indian tribe of New Mexico, United States.

 It is unknown how old the game is.

 The game was described by Stewart Culin in his book "Games of the North American Indians Volume 2: Games of Skill" (1907).

 In this book, it was named Awithlaknan Mosona.

 Awithlaknannai Mosona resembles another Zuni board game called Kolowis Awithlaknannai (Fighting Serpents) with few minor differences.

 The former having a smaller board, and depending upon the variant, it also has less lines joining the intersection points.

 The rules are the same.

 Awithlaknannai Mosona belongs to the draughts and Alquerque family of games as pieces hop over one another when capturing.

 It is actually more related to Alquerque, since the board is made up of intersection points and lines connecting them.
</item 16>

<item 17>
The text surveys diverse religious, political, civic, and governmental groups. The Atman Foundation, a Brahma Kumaris offshoot, faced a false collective-suicide
scare in Tenerife. Montenegro’s 2006 “Eagle’s Flight” operation arrested 17 alleged militants. Greece’s anarchist Conspiracy of Fire Cells carried out bombings;
the Indian National Council supported independence efforts. Other entries cover Sahara-Sahel environmental work, a declining Indian Trotskyist group,
Arab-American civil rights, diplomacy,
</item 17>

<item 18>
Mactan, a densely populated Cebu island, has 470,000 residents. Sino-Tibetan is a 400-plus-language family. Sikh culture intertwines faith and Punjabi heritage.
Amka is an Israeli moshav founded by Yemenite Jews. Endangered Costa Rican Maléku and Cabécar contrast with widely spoken Paraguayan Guarani.
Indigenous-language initiatives include Australia’s Ngapartji Ngapartji project. Haisla live in British
</item 18>

<item 19>
Church of the Guanche People
The Church of the Guanche People (Spanish: "Iglesia del Pueblo Guanche" ) is a religious organisation, founded in 2001 in the city of San Cristóbal de La Laguna
(Tenerife, Canary Islands, Spain).

 It aims to perpetuate and spread the pagan religion of the ancient Guanche people.
</item 19>

<item 20>
Ewe people
The Ewe people (Ewe: "Eʋeawó" , lit.

 "Ewe people"; or " Eʋedukɔ́ ", lit.

 "Ewe nation","Eʋenyigba" Eweland;) are an African ethnic group.

 They are the largest ethnic group in Togo (32%), the third largest ethnic group in Ghana (14%), and are a minority ethnic group in southern Benin, Ivory Coast
and Nigeria.

 They speak the Ewe language (Ewe: "Eʋegbe" ) which belongs to the Niger-Congo family of languages.

 They are related to other speakers of Gbe languages, such as, the Fon, Gen, Phla Phera, and the Aja people of Togo and Benin.
</item 20>
=== END ITEM id=f4eeeaf15b5ca3d1 ===

=== ITEM id=44501c726c6425d8 ===
Gold sentences and facts:
Sentence 0: Scott Treleaven is a Canadian artist whose work employs a variety of media including collage, film, video, drawing, photography and installation.
  Fact 0.0: Scott Treleaven is a Canadian artist.
  Fact 0.1: Scott Treleaven's work employs a variety of media.
  Fact 0.2: The media employed in Scott Treleaven's work include collage, film, video, drawing, photography and installation.
Sentence 1: Edmund Mortimer (21 August 1874 – 21 May 1944) was an American actor and film director.
  Fact 1.0: Edmund Mortimer's dates are 21 August 1874 to 21 May 1944.
  Fact 1.1: Edmund Mortimer was an American actor.
  Fact 1.2: Edmund Mortimer was an American film director.

Retrieved items:
<item 1>
Edmund Mortimer (actor)
Edmund Mortimer (21 August 1874 – 21 May 1944) was an American actor and film director.

 He appeared in 251 films between 1913 and 1945.

 He also directed 23 films between 1918 and 1928.

 He was born in New York, New York and died in Los Angeles, California.
</item 1>

<item 2>
John Dunning (film producer)
John Dunning (April 27, 1927–September 19, 2011) was a pioneering Canadian film producer from Montreal who co-founded the Canadian film production company
Cinépix and produced early works by notable Canadian directors David Cronenberg and Ivan Reitman.

 Dunning launched Cinépix with partner André Link in Montreal in the early 1960s.

 Their biggest commercial success—and the first Canadian box office hit—came with Reitman’s "Meatballs" (1979).
</item 2>

<item 3>
John Biddle (yachting cinematographer)
John Scott Biddle (1925–2008) was a foremost yachting cinematographer and lecturer, establishing a film-making career that spanned more than forty years.

 His films captured not only the technical aspects of sailing but also the human story in events as tranquil as a Nova Scotia cruise and as grand as the
America's Cup Races.
</item 3>

<item 4>
Henry Murdoch
Henry Murdoch (17 September, 1920 - 24 April, 1987), born as George Henry Murdock, was an Australian aboriginal actor and stockman who appeared in Australian
films of the 1940s and 1950s.

 He was working as stockman in Rockhampton when discovered by Ralph Smart, who was helping make "The Overlanders" (1946).

 The film's director, Harry Watt, later claimed Murdoch and fellow aboriginal actor Clyde Combo "proved to be first-class actors and were exceedingly quick
witted and intelligent.

 They certainly disproved the conventional idea that the Australian aboriginal is an animalistic caveman."
</item 4>

<item 5>
Ridley Scott
Sir Ridley Scott (born 30 November 1937) is an English film director and producer.

 Following his commercial breakthrough with the science-fiction horror film "Alien" (1979), his best known works include the neo-noir dystopian science fiction
film "Blade Runner" (1982), historical drama and Best Picture Oscar winner "Gladiator" (2000), and science fiction film "The Martian" (2015).
</item 5>

<item 6>
Edmund Mortimer, 2nd Baron Mortimer
Edmund Mortimer, 2nd Lord Mortimer (1251 – 17 July 1304) was the second son and eventual heir of Roger Mortimer, 1st Baron Mortimer.

 His mother was Maud de Braose.

 As a younger son, Edmund had been intended for clerical or monastic life, and had been sent to study at Oxford University.
</item 6>

<item 7>
Scott Free Productions
Scott Free Productions is a British film and television production company founded by filmmakers and brothers Ridley Scott and Tony Scott.

 They formed the feature film development company Percy Main Productions in 1980, naming the company after the English village Percy Main, where their father
grew up.

 The company was renamed to Scott Free Productions in 1995.

 Scott Free has produced films ranging from the 2000 Hollywood blockbuster "Gladiator" (2000) to "smaller pictures" like "Cracks" (2009).

 Between productions of "White Squall" (1996) and "G.I. Jane" (1997), Ridley Scott reorganized the company.
</item 7>

<item 8>
Rob Bottin
Robin R. Bottin (born April 1, 1959) is an American special make-up effects creator.

 Known for his collaborations with directors John Carpenter, Paul Verhoeven and David Fincher, Bottin worked with Carpenter on both "The Fog" and "The Thing",
with Verhoeven on "RoboCop", "Total Recall" and "Basic Instinct", and with Fincher on "Se7en" and "Fight Club".

 His other film credits include "Legend", "Innerspace" and "Fear and Loathing in Las Vegas".
</item 8>

<item 9>
Peter Jackson
Sir Peter Robert Jackson {'1': ", '2': ", '3': ", '4': "} (born 31 October 1961) is a New Zealand film director, screenwriter and film producer.

 He is best known as the director, writer, and producer of "The Lord of the Rings" trilogy (2001–03) and "The Hobbit" trilogy (2012–14), both of which are
adapted from the novels of the same name by J. R. R. Tolkien.

 Other notable films include the critically lauded drama "Heavenly Creatures" (1994), the mockumentary "Forgotten Silver" (1995), the horror comedy "The
Frighteners" (1996), the epic monster remake film "King Kong" (2005), and the supernatural drama film "The Lovely Bones" (2009).

 He also produced "District 9" (2009), "The Adventures of Tintin: The Secret of the Unicorn" (2011), and the documentary "West of Memphis" (2012).
</item 9>

<item 10>
Edmund Mortimer (1302–1331)
Sir Edmund Mortimer (1302/1303 – 16 December 1331) was the eldest son of Roger Mortimer, 1st Earl of March and Joan de Geneville, 2nd Baroness Geneville.

 By his wife Elizabeth de Badlesmere he was the father of Roger Mortimer, 2nd Earl of March.

 Though Edmund survived his father by one year, he did not inherit his father's lands and titles as they were forfeited to the Crown and his son only reacquired
them gradually.
</item 10>

<item 11>
Tommy Atkins (director)
Tommy Atkins was an American director of the silent and early sound film eras.

 Born on July 18, 1887 in Springfield, Massachusetts, he would make his entrance into the film industry as the assistant director to Ralph Ince on the 1920
silent film, "Out of the Snows".

 It would be another eight years before he would make another film, again as assistant director, this time for FBO Pictures, on another silent film, "Crooks
Can't Win".

 He'd work as the assistant director on another sixteen films between 1928 and 1934, the most notable of which would be 1933's "Morning Glory", directed by
Lowell Sherman and starring Katharine Hepburn and Douglas Fairbanks Jr..

 In 1934 he would be given the chance to helm his first picture, "The Silver Streak", which was one of the top money-makers for RKO Pictures that year.

 He would only direct two more films, the second of which, "Hi, Gaucho!

", he would also write the story for.
</item 11>

<item 12>
Alexander Butler
Alexander Butler was a British film director who made over sixty features and short films during the 1910s and 1920s including many for G.B. Samuelson's
production company.

 Butler directed several British films in Hollywood in 1920, where Samuelson had made an arrangement with Universal Pictures.

 Amongst his notable films are the Sherlock Holmes adaptation "The Valley of Fear" (1916) and the early British horror film "The Beetle" (1919).
</item 12>

<item 13>
Scott Treleaven
Scott Treleaven is a Canadian artist whose work employs a variety of media including collage, film, video, drawing, photography and installation.
</item 13>

<item 14>
Bill Scott (author)
William Neville "Bill" Scott OAM (4 October 1923 – 22 December 2005) was an Australian author, folklorist, songwriter, poet and a collector of bush ballads and
Australian folk history.

 He has published anthologies of Australian bush songs, including the best selling book "The Complete Book of Australian Folklore" published in 1976.

 He was awarded the Order of Australia in 1992 for his contributions to folklore, folk music and Australian literature.

 He was considered a living treasure and his anthologies of songs and his donated collections continue his legacy.
</item 14>

<item 15>
Chris Gorak
Chris Gorak is an American film director who started as an art director and production designer.

 He directed the 2006 film "Right at Your Door" and the 2011 film "The Darkest Hour".

 Gorak began working in the film industry in the 1990s as an art director.

 In the 2000s, he worked on several films as production designer before becoming a film director.
</item 15>

<item 16>
Sam Taylor (director)
Sam Taylor (August 13, 1895, New York City – March 6, 1958, Santa Monica) was a film director, screenwriter, and producer, most active in the silent film era.

 Taylor is best known for his comedic directorial work with Harold Lloyd and Mary Pickford, and also later worked with Laurel and Hardy.
</item 16>

<item 17>
The entries profile filmmakers, producers, performers, and artists: Tim Bedore is a Chicago-born comedian; Rogue One (2016) depicts rebels stealing Death Star
plans; Frederick K. Keller, Peter Guber, Baltasar Kormákur, Steve Rash, Jonathan Kaplan, Kurt Voss, Jim Sharman, Barry Sandler, and Howard Rosenman are
directors or producers. Other highlights include Titan A.E.’s commercial failure; Vito Russo’s documentary; Scott Free’s founding by the
</item 17>

<item 18>
Dan Ouellette
Giger and Beksinski, and he has been featured in magazines internationally.

 David Bowie commented while looking at Dan's art that he has noticed a strong influence of science fiction on contemporary art.

 Giger saw a different aspect, saying simply "Very bony."

 He grew to adore the cinema of Fellini and later to marvel at Lynch's "Eraserhead".

 Rather than pursue a formal education in the fine arts he chose to study the craft of film making and after college he became a production designer working on
feature films in New York City starting with his work as a production designer for Hal Hartley in 1990 with Trust and then, in 1992, with Simple Men.
</item 18>

<item 19>
Edmund Mortimer, 5th Earl of March
Edmund de Mortimer, 5th Earl of March and 7th Earl of Ulster (6 November 1391 – 18 January 1425) was an English nobleman.

 A great-great-grandson of King Edward III of England, he was heir presumptive to King Richard II of England, his first cousin twice removed, when Richard II
was deposed in favour of Henry IV.

 Edmund Mortimer's claim to the throne was the basis of rebellions and plots against Henry IV and his son Henry V, and was later taken up by the House of York
in the Wars of the Roses, though Mortimer himself was an important and loyal vassal of Henry V and Henry VI.

 Edmund Mortimer was the last Earl of March of the Mortimer family.
</item 19>

<item 20>
Richard Estes
Richard Estes (born May 14, 1932 in Kewanee, Illinois) is an American artist, best known for his photorealist paintings.

 The paintings generally consist of reflective, clean, and inanimate city and geometric landscapes.

 He is regarded as one of the founders of the international photo-realist movement of the late 1960s, with such painters as John Baeder, Ralph Goings, Chuck
Close, Audrey Flack, and Duane Hanson.

 Author Graham Thompson writes "One demonstration of the way photography became assimilated into the art world is the success of photorealist painting in the
late 1960s and early 1970s.

 It is also called super-realism or hyper-realism and painters like Richard Estes, Denis Peterson, Audrey Flack, and Chuck Close often worked from photographic
stills to create paintings that appeared to be photographs."
</item 20>
=== END ITEM id=44501c726c6425d8 ===
