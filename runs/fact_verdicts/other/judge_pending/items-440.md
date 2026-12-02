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

=== ITEM id=403458b5bea85631 ===
Gold sentences and facts:
Sentence 0: On May 1 , 2017 , Slasher began filming a second season in Orangeville , Ontario , Canada . Shaftesbury Films confirmed that the series will not be returning to Super Channel or Chiller for a second season . However , Netflix acquired the rights to the second season . The second season was released via Netflix on October 17 , 2017 .
  Fact 0.0: Slasher began filming a second season on May 1, 2017.
  Fact 0.1: Slasher filmed its second season in Orangeville, Ontario, Canada.
  Fact 0.2: Shaftesbury Films confirmed that Slasher will not return to Super Channel or Chiller for a second season.
  Fact 0.3: Netflix acquired the rights to the second season of Slasher.
  Fact 0.4: The second season of Slasher was released via Netflix on October 17, 2017.
Sentence 1: The first season , retroactively subtitled The Executioner , was produced in association with the Canadian network Super Channel , Slasher was the first original series by U.S. TV channel Chiller , which premiered the series on Friday , March 4 , 2016 , at 9 : 00 pm EST . Super Channel aired the show 's Canadian premiere on April 1 , 2016 . The series first season , which centered on a mysterious figure billed as `` The Executioner '' terrorizing the fictional town of Waterbury , Canada , was filmed between July and October 2015 in Sudbury , Parry Sound , and Sault Ste . Marie , Ontario .
  Fact 1.0: The first season of Slasher, retroactively subtitled The Executioner, was produced in association with the Canadian network Super Channel.
  Fact 1.1: Slasher was the first original series by U.S. TV channel Chiller.
  Fact 1.2: Chiller premiered the series on Friday, March 4, 2016, at 9:00 pm EST.
  Fact 1.3: Super Channel aired the show's Canadian premiere on April 1, 2016.
  Fact 1.4: The first season of Slasher centered on a mysterious figure billed as 'The Executioner'.
  Fact 1.5: The Executioner terrorized the fictional town of Waterbury, Canada.
  Fact 1.6: The first season was filmed between July and October 2015.
  Fact 1.7: The first season was filmed in Sudbury, Parry Sound, and Sault Ste. Marie, Ontario.

Retrieved items:
<item 1>
Slasher (TV series)
Slasher ( TV series ) - wikipedia Slasher ( TV series ) Jump to : navigation , search Slasher Genre Anthology Horror Slasher Drama Created by Aaron Martin
Starring Katie McGrath Brandon Jay McLaren Steve Byers Patrick Garrow Dean McDermott Leslie Hope Lovell Adams - Gray Jim Watson Christopher Jacot Paulino Nunes
Ty Olsson Joanne Vannicola Sebastian Pigott Madison Cheeatow Melinda Shankar Kaitlyn Leeb Rebecca Liddiard Paula Brancati Composer ( s ) Shawn Pierce Country of
origin Canada Original language ( s ) English No. of seasons No.
</item 1>

<item 2>
Slasher (TV series)
Season 2 : Guilty Party ( 2017 ) ( edit ) Slasher 's 8 - episode second season centers around a horrific secret that a group of former summer camp counselors
have buried long ago . Due to a changing circumstance , they must return to their resort in the dead of winter to retrieve the body of Talvinder , whom they
murdered while they were camp counsellors , five years earlier . They get surprised when they ca n't find the body at the campsite . Later , the group start
dying one by one at the hands of a mysterious person wearing a parka , which also alerts the second group of counselors at the resort . Eventually , it 's
revealed that Judith is the killer , and another character , Wren , is actually Owen `` Wren '' Turnbull , her son who committed suicide after being framed for
Talvinder 's murder , and is a figment of Judith 's imagination . Owen wrote a letter to his mother , asking her to get justice for him before hanging himself .
</item 2>

<item 3>
Slasher (TV series)
Saving Hope , Degrassi : The Next Generation , Being Erica ) . Though the script did not receive immediate interest , Shaftesbury Films would discover and
option it to prospective broadcasters . The script would land at Canadian premium network Super Channel , who , their interest piqued in part by Slasher 's
fixed - end format , would order it as a series . The American network Chiller , which specializes in the horror / thriller genre , would join in production
sometime after Super Channel ; Slasher would be Chiller 's first foray into original scripted series content . Production on Slasher 's 8 - episode first season
was announced on July 28 , 2015 , with filming taking place between then and October 2015 . Three Northern Ontario municipalities -- the cities of Sudbury and
Sault Ste . Marie and the town of Parry Sound -- would stand in for the show 's fictitious location , the town of Waterbury . A first trailer for the series
would be released on November 26 , 2015 .
</item 3>

<item 4>
Slasher (TV series)
Not wanting to have the show 's killer be `` a mythological creature '' ( as he feels the killers in most slasher films do not have much mystery surrounding
them ) , Martin also uses elements of the traditional whodunit in Slasher : The show 's characters , many of whom have mysterious backgrounds -- and their own
reasons for possibly being the killer -- are featured , explored , and eliminated from consideration , one by one ( either through death or the natural
deductive process ) , until the `` all too human '' killer and their motivations for their actions are revealed . Plot ( edit ) Season 1 : the Executioner (
2016 ) ( edit ) Slasher 's 8 - episode first season centers around Sarah Bennett who , with husband Dylan , moves back to the town of her birth , Waterbury ( a
fictional town in Canada ) , and into her parents ' former home . It was in that house on Halloween Night 1988 where both of her parents , Bryan and Rachel ,
were murdered . Rachel was pregnant with Sarah at the time of her murder , with police discovering the killer holding Rachel 's newborn baby after the slayings
.
</item 4>

<item 5>
Slasher (TV series)
Super Channel aired the show 's Canadian premiere on April 1 , 2016 . The series first season , which centered on a mysterious figure billed as `` The
Executioner '' terrorizing the fictional town of Waterbury , Canada , was filmed between July and October 2015 in Sudbury , Parry Sound , and Sault Ste . Marie
, Ontario . On May 1 , 2017 , Slasher began filming a second season in Orangeville , Ontario , Canada . The licensing rights for the second season was acquired
by Netflix . The season was released as a `` Netflix Original '' title in various countries on October 17 , 2017 . The second season titled Slasher : Guilty
Party is centered on a group of former summer camp counselors who return to an isolated campground in order to bury their sins of the past , before being
targeted , one by one , by an unknown killer .
</item 5>

<item 6>
Slasher (TV series)
The Futon Critic . July 28 , 2016 . Retrieved March 6 , 2016 . ^ Jump up to : `` Lights , camera , action ... ' Slasher ' TV series begins filming in
Orangeville '' . Orangeville Banner . May 1 , 2017 . Retrieved May 2 , 2017 . ^ Jump up to : `` Slasher returns for a second season '' . Playback Online . May 9
, 2017 . Retrieved September 29 , 2017 . Jump up ^ Moore , Kasey ( September 20 , 2017 ) . `` October 2017 New Netflix Releases '' . WhatsonNetlix . Retrieved
September 20 , 2017 . Jump up ^ Urqyhart - White , Alaina ( October 17 , 2017 ) . `` Is ' Slasher 2 : Guilty Party ' A True Story ? The Netflix Series Honors
Some Legendary Horror Classics '' . Bustle . Retrieved October 18 , 2017 . ^ Jump up to : Patrick Hipes .
</item 6>

<item 7>
Slasher (TV series)
Showbuzzdaily . Archived from the original on April 16 , 2016 . Retrieved May 8 , 2016 . CS1 maint : Unfit url ( link ) Jump up ^ Pucci , Douglas ( April 18 ,
2016 ) . `` Friday Final Nationals : CBS and ABC Lead Prime Time '' . Programming Insider . Retrieved May 8 , 2016 . Jump up ^ Mario Giglio ( November 27 , 2015
) . `` Slasher : Erster Trailer zur Horrorserie von Chiller '' . Serienjunkies . Jump up ^ `` Aaron Martin Talks Slasher 's First Season And Teases The Finale ,
'' from TheTeleVixen , 4 / 15 / 2016 Jump up ^ `` ' Slasher ' : Guts & gore galore and 5 more reasons to watch Chiller 's first scripted series '' . Zap2it.com
. March 4 , 2016 . Retrieved March 27 , 2016 .
</item 7>

<item 8>
Slasher (TV series)
They 're all bright eyed , bushy tailed , ready to live an alternative lifestyle in the midst of nature . Quite different from how it is now . Especially with a
chainsaw revving in the distance . Renée finds a box of things from 2012 marked Camp Motega . She looks through it and comes across the files of the group of
friends , from Andi ( Rebecca Liddiard ) to Talvinder to Dawn and the rest . And then we see Wren . Outside the killer , covered in blood , arrives on
snowmobile . He runs Mark down hard . Then he puts a couple bullets into Renée as she runs away . She does n't make it very far . The killer takes the file from
her , then we hear the sounds of him running her over , the wet sounds of the blood , her last scream . 15 7 `` Dawn of the Dead '' Felipe Rodriguez Amanda
Fahey October 17 , 2017 ( 2017 - 10 - 17 ) Five years ago , Talvinder ( Melinda Shankar ) and Dawn ( Paula Brancati ) are close .
</item 8>

<item 9>
Slasher (TV series)
However , Netflix acquired the rights to the second season . The second season was released via Netflix on October 17 , 2017 . Reception ( edit ) Slasher has
received positive reviews . Zap2it called the series `` a whole lot of fun '' and `` something for everyone , '' praising the series ' anthology nature , its
cast of characters , storyline , plot twists , bloody violence , and even the series - within - the - series Falcon Husbandry ( shown as a favorite of Robin and
Justin 's in Episode 2 ) . Bloody Disgusting awarded the show four skulls out of five , praising Katie McGrath as a great `` protagonist and possible final girl
'' and the series ' decision to feature an adult cast , rather than teenagers , with well - developed characters and a `` decidedly classic '' presentation . On
the occasion of Slasher 's Super Channel premiere , The Globe and Mail 's John Doyle , while remarking that it `` is no masterpiece of horror , nor was it meant
to be , '' called the show `` very well - crafted , '' praising its `` exceptional cast '' and tight pacing , and noting fans of gory horror will appreciate its
bloody scenes .
</item 9>

<item 10>
Slasher (TV series)
5 5 `` Ill - Gotten Gains '' Craig David Wallace Aaron Martin March 25 , 2016 ( 2016 - 03 - 25 ) 0.053 June 's rotted remains are discovered . Cam and Sarah
argue over suspicions each other have about the killer ; Alan learns about the argument and advises Sarah to be careful . Sarah and Robin discover a `` murder
kit '' in Alan 's church office , later discovering Alan needs the contents for a BDSM session . Sarah discovers her parents ' sex videos feature a young Tom
Winston . Alison asks The Executioner on - air for an interview who obliges and , in full costume , speaks with Alison at an abandoned foundry . Alison confides
to Lisa Ann that she fabricated evidence in the Bulletin that tied Benny Peterson to his daughter 's disappearance . Heading to New York , Alison gets into a
courtesy limo driven by the Executioner , who takes her back to the foundry and slashes her throat ; her head is later found in a restaurant 's deep fryer as
punishment for her greed .
</item 10>

<item 11>
Slasher (TV series)
When Keira wakes up she sees Peter hanging . She also finds a letter Peter wrote to Talvinder 's parents , confessing to the crime , trying to give them closure
. Admitting that Owen was innocent , they laid the crime on him . Skip ahead a bit : Keira is safe , back home . She meets with Dawn , who 's preparing to turn
herself in to the police , to atone for her terrible sins . From a distance , Judith watches them , still followed by the haunting ghost of her son . Neither of
them have forgotten Dawn , they 'll wait until she 's free . Development and production ( edit ) Aaron Martin was inspired to write Slasher after his work on
the first season of the medical series Saving Hope , including his writing of two Hope episodes where , in his words , `` people got chopped up . '' Martin
would write the first episode of Slasher as a spec script , with two intentions for doing so : To offer it to prospective studios , and to show a writing style
that was different from his previous work ( e.g. Saving Hope , Degrassi : The Next Generation , Being Erica ) .
</item 11>

<item 12>
Slasher (TV series)
Twitter.com . Retrieved 2016 - 08 - 17 . ^ Jump up to : `` Slasher Premieres With Two Back - to - Back Episodes , '' from TheTeleVixen.com , 3 / 2 / 2016 ^ Jump
up to : Recap for Slasher Season 1 , Episode 3 from ChillerTV.com ^ Jump up to : Mario Giglio . `` Slasher : Chiller stellt Cast seiner Horrorserie auf '' .
Serienjunkies ( in German ) . Jump up ^ Recap of Chiller Season 1 , Episode 6 from ChillerTV.com ^ Jump up to : `` John Doyle : If gore 's your thing , Slasher
will slay you , '' from The Globe and Mail , 4 / 3 / 2016 Jump up ^ `` Erin Karpluk Ventures Into New Territory on ' Slasher ' , '' from TheTelevixen.com , 3 /
25 / 2016 Jump up ^ Recap of Slasher Season 1 , Episode 2 from ChillerTV.com ^ Jump up to : Metcalf , Mitch ( March 7 , 2016 ) .
</item 12>

<item 13>
Slasher (TV series)
Awards and accolades ( edit ) Year Award Nominee ( s ) Result 2017 5th Annual Canadian Screen Awards Best TV Movie or Limited Series Slasher Nominated Best
Direction in a Dramatic Program or Limited Series Nominated Best Writing in a Dramatic Program or Limited Series Nominated Best Performance by an Actor in a
Leading Role in a Dramatic Program or Limited Series Steve Byers Nominated Best Performance by an Actress in a Featured Supporting Role in a Dramatic Program or
Series Wendy Crewson Won International broadcast ( edit ) On May 25 , 2016 , the entire first season of Slasher became available to stream instantly on Netflix
US . On October 17 , 2017 , the full second season of Slasher became available to stream on Netflix in various countries . References ( edit ) Jump up ^
Brzoznowski , Kristin . `` Super Channel Sets April Premiere for Original Series Slasher '' . TVDrama.ws . World Screen ( WSN Inc . ) . Retrieved 6 March 2016 .
^ Jump up to : `` Chiller and Shaftesbury Announce Start of Production and Cast for `` Slasher '' `` .
</item 13>

<item 14>
Slasher (TV series)
Four weeks later , a reconciled Sarah and Dylan leave Waterbury , with Robin showing their former house to two prospective buyers and their young daughter , who
snaps the neck of a stray cat in the yard . Season 2 : Guilty Party ( 2017 ) ( edit ) No . overall No. in season Title Directed by Written by Original air date
9 `` Six Feet Under '' Felipe Rodriguez Aaron Martin October 17 , 2017 ( 2017 - 10 - 17 ) Five years ago , a group of six summer camp counselors , Peter , Dawn
, Noah , Susan , Andi and Talvinder drive beyond camp limits to party . That night , Susan tells the group that she 's found a good swimming hole , so the group
follows her , but only Talivinder is excited about the find until she reaches the clearing , finding it lined with torches as Andi informs her that she is going
to stand trial for being ' a nasty bitch ' . The other five members then drag what they think to be Talivinder 's dead body into the woods , until at the place
where they plan to hide her body she regains consciousness .
</item 14>

<item 15>
Slasher (TV series)
^ Jump up to : Patrick Hipes . `` Chiller Unveils First Original Series ' Slasher ' , More New Movies '' . Deadline Hollywood . ^ Jump up to : `` Slasher
delivers a good old - fashioned murder mystery , '' from The TV Junkies , 3 / 3 / 2016 ^ Jump up to : `` A Conversation with ' Slasher ' Creator Aaron Martin ,
'' from TheTelevixen , 3 / 4 / 2016 ^ Jump up to : `` Katie McGrath , Brandon Jay McLaren , Wendy Crewson & More To Star In Chiller 's Anthology Series '
Slasher ' '' . TVWise . Jump up ^ Apr 1 ( 2016 - 04 - 01 ) . `` Steve Byers on Twitter : `` Welcome to Waterbury Canada . # Slasher starts any minute on @
SuperChannel @ SlasherSeries '' . Twitter.com . Retrieved 2016 - 08 - 17 .
</item 15>

<item 16>
Slasher (TV series)
of seasons No. of episodes 16 ( list of episodes ) Production Executive producer ( s ) Aaron Martin Greg Phillips Jonathan Ford Christina Jennings Scott Garvie
Location ( s ) Ontario , Canada Editor ( s ) Erin Deck Camera setup Single - camera Running time 46 - 53 minutes Production company ( s ) Shaftesbury Films
Super Channel ( season 1 ) TVA Group ( season 2 ) Distributor Content Media Corporation Release Original network Super Channel ( Canada , season 1 ) Chiller (
USA , season 1 ) Netflix ( season 2 ) Original release March 4 , 2016 ( 2016 - 03 - 04 ) -- present External links Website www.netflix.com/title/80105452
Slasher is a Canadian television horror anthology series created by Aaron Martin . The first season , retroactively subtitled The Executioner , was produced in
association with the Canadian network Super Channel , Slasher was the first original series by U.S. TV channel Chiller , which premiered the series on Friday ,
March 4 , 2016 , at 9 : 00 pm EST . Super Channel aired the show 's Canadian premiere on April 1 , 2016 .
</item 16>

<item 17>
Slasher (TV series)
14 6 `` Drone '' Felipe Rodriguez Floyd Kane October 17 , 2017 ( 2017 - 10 - 17 ) Back in the past , Mark ( Paulino Nunes ) is having sex in the kitchen with
Stephanie , taking pictures . It 's in a restaurant , not far from the staff just outside . In through the door comes a scruffy looking dude ( Dean McDermott )
. He 's pissed at Mark , whose client killed his son in a drunk driving incident ; he obviously got the guy off for the death . The lawyer claims he was just
doing a job , but this is not the end . Moments later , the man blows Stephanie 's brains out in front of everybody . He points the gun at Mark , shooting him
twice , before turning the gun on himself . Back to the retreat , where Peter ( Lovell Adams - Grey ) and Keira ( Madison Cheeatow ) have found the corpse of
Talvinder ( Melinda Shankar ) with a burned up Noah ( Jim Watson ) underneath . Turns out he 's still alive . They get him inside , trying to help with his burn
wounds . A brutal situation .
</item 17>

<item 18>
Slasher (TV series)
Aaron Martin , the series ' creator / producer , acknowledged gaining inspiration for the format from American Horror Story , stating that , should Slasher have
subsequent seasons , the AHS style of self - contained storylines would be used along with , ideally , the reliance on as many actors from previous seasons as
possible to portray brand new roles . Martin aims to tell `` a modern - day monster story '' in Slasher , combining three of his favorite genres : The
contemporary murder mystery ( a la Broadchurch ) , the works of Agatha Christie ( one of Martin 's favorite crime writers ) , and the classic slasher films he
grew up with . In terms of the latter , Martin has specifically cited the influences of Halloween and It Follows in Slasher 's use of a mysterious singular
embodiment that is responsible for a series of killings .
</item 18>

<item 19>
Slasher (TV series)
A first trailer for the series would be released on November 26 , 2015 . Unlike most TV series that film their episodes in order , Slasher , under the direction
of Craig David Wallace , was shot as if it were a `` super-sized '' movie : Scenes from multiple episodes were shot at the same time , with the availability of
locations and cast being factored in . The out - of - order schedule allowed the actors to know of their characters ' fates , especially those who had to film
their death scenes one day but return later to film earlier scenes as necessary . As an example of this , Martin cited Mark Ghanimé 's first day on set , when
his character , Justin Faysal , was laid out in a casket for a scene early in Slasher 's third episode ( Justin 's death , which took place in Episode 2 , would
be filmed later on ) . On May 1 , 2017 , Slasher began filming a second season in Orangeville , Ontario , Canada . Shaftesbury Films confirmed that the series
will not be returning to Super Channel or Chiller for a second season .
</item 19>

<item 20>
Slasher (TV series)
Contents ( hide ) 1 Background 2 Plot 2.1 Season 1 : The Executioner ( 2016 ) 2.2 Season 2 : Guilty Party ( 2017 ) 3 Cast and characters 3.1 Recurring cast
members 3.2 Season 1 : The Executioner 3.2. 1 Main 3.2. 2 Recurring 3.3 Season 2 : Guilty Party 4 Episodes 4.1 Season 1 : The Executioner ( 2016 ) 4.2 Season 2
: Guilty Party ( 2017 ) 5 Development and production 6 Reception 6.1 Awards and accolades 7 International broadcast 8 References 9 External links Background (
edit ) Slasher employs a season - long anthology format , with an overarching mystery storyline that will be resolved upon the season 's conclusion .
</item 20>
=== END ITEM id=403458b5bea85631 ===

=== ITEM id=78f67244e3e60d86 ===
Gold sentences and facts:
Sentence 0: The Cylinder 's text has traditionally been seen by biblical scholars as corroborative evidence of Cyrus ' policy of the repatriation of the Jewish people following their Babylonian captivity ( an act that the Book of Ezra attributes to Cyrus ) , as the text refers to the restoration of cult sanctuaries and repatriation of deported peoples . This interpretation has been disputed , as the text identifies only Mesopotamian sanctuaries , and makes no mention of Jews , Jerusalem , or Judea . The Cylinder has also been referred to by Mohammad Reza Pahlavi , the last Shah of Iran as the first declaration of universal human rights , a view rejected by some historians as anachronistic and a misunderstanding of the Cylinder 's generic nature as a typical statement made by a new monarch at the beginning of his reign . Neil MacGregor , Director of the British Museum , has stated that the cylinder was `` the first attempt we know about running a society , a state with different nationalities and faiths -- a new kind of statecraft . '' It was adopted as a national symbol of Iran by the Imperial State which put it on display in Tehran in 1971 to commemorate 2,500 year celebration of the Persian Empire . On October 14 , the Mohammad Reza Shah 's sister , Princess Ashraf Pahlavi , presented the United Nations Secretary General U Thant with a replica of the Cylinder . The princess asserted that `` the heritage of Cyrus was the heritage of human understanding , tolerance , courage , compassion and , above all , human liberty '' .
  Fact 0.0: The Cylinder's text has traditionally been seen by biblical scholars as corroborative evidence of Cyrus' policy of repatriating the Jewish people after their Babylonian captivity.
  Fact 0.1: The Book of Ezra attributes the repatriation of the Jewish people after their Babylonian captivity to Cyrus.
  Fact 0.2: The Cylinder's text refers to the restoration of cult sanctuaries.
  Fact 0.3: The Cylinder's text refers to the repatriation of deported peoples.
  Fact 0.4: The interpretation of the Cylinder's text as evidence of Cyrus' repatriation policy has been disputed.
  Fact 0.5: The Cylinder's text identifies only Mesopotamian sanctuaries.
  Fact 0.6: The Cylinder's text makes no mention of Jews, Jerusalem, or Judea.
  Fact 0.7: Mohammad Reza Pahlavi, the last Shah of Iran, referred to the Cylinder as the first declaration of universal human rights.
  Fact 0.8: Some historians reject the view that the Cylinder is the first declaration of universal human rights.
  Fact 0.9: Some historians consider the view that the Cylinder is the first declaration of universal human rights anachronistic.
  Fact 0.10: Some historians consider the view that the Cylinder is the first declaration of universal human rights a misunderstanding of the Cylinder's generic nature.
  Fact 0.11: The Cylinder is a typical statement made by a new monarch at the beginning of his reign.
  Fact 0.12: Neil MacGregor, Director of the British Museum, has stated that the Cylinder was "the first attempt we know about running a society, a state with different nationalities and faiths -- a new kind of statecraft."
  Fact 0.13: The Imperial State of Iran adopted the Cylinder as a national symbol of Iran.
  Fact 0.14: The Imperial State put the Cylinder on display in Tehran in 1971.
  Fact 0.15: The 1971 display in Tehran commemorated the 2,500 year celebration of the Persian Empire.
  Fact 0.16: On October 14, Princess Ashraf Pahlavi, the sister of Mohammad Reza Shah, presented United Nations Secretary General U Thant with a replica of the Cylinder.
  Fact 0.17: Princess Ashraf Pahlavi asserted that "the heritage of Cyrus was the heritage of human understanding, tolerance, courage, compassion and, above all, human liberty."

Retrieved items:
<item 1>
Fundamental rights in India
A notable development during that period having significant effect on the Indian constitution took place on 10 December 1948 when the United Nations General
Assembly adopted the Universal Declaration of Human Rights and called upon all member states to adopt these rights in their respective constitutions . The
fundamental rights were included in the First Draft Constitution ( February 1948 ) , the Second Draft Constitution ( 17 October 1948 ) and final Third Draft
Constitution ( 26 November 1949 ) , prepared by the Drafting Committee . Significance and characteristics ( edit ) The fundamental rights were included in the
constitution because they were considered essential for the development of the personality of every individual and to preserve human dignity . The writers of
the constitution regarded democracy of no avail if civil liberties , like freedom of speech and religion were not recognised and protected by the State .
According to them , `` democracy '' is , in essence , a government by opinion and therefore , the means of formulating public opinion should be secured to the
people of a democratic nation . For this purpose , the constitution guaranteed to all the citizens of India the freedom of speech and expression and various
other freedoms in the form of the fundamental rights .
</item 1>

<item 2>
Two Treatises of Government
It is evident that all human beings -- as creatures belonging to the same species and rank and born indiscriminately with all the same natural advantages and
faculties -- are equal amongst themselves . They have no relationship of subordination or subjection unless God ( the lord and master of them all ) had clearly
set one person above another and conferred on him an undoubted right to dominion and sovereignty . The work of Thomas Hobbes made theories based upon a state of
nature popular in 17th - century England , even as most of those who employed such arguments were deeply troubled by his absolutist conclusions . Locke 's state
of nature can be seen in light of this tradition . There is not and never has been any divinely ordained monarch over the entire world , Locke argues . However
, the fact that the natural state of humanity is without an institutionalized government does not mean it is lawless . Human beings are still subject to the
laws of God and nature . In contrast to Hobbes , who posited the state of nature as a hypothetical possibility , Locke takes great pains to show that such a
state did indeed exist .
</item 2>

<item 3>
Fundamental rights in India
In 1931 , the Indian National Congress ( the largest Indian political party of the time ) adopted resolutions committing itself to the defence of fundamental
civil rights , as well as socio - economic rights such as the minimum wage and the abolition of untouchability and serfdom . Committing themselves to socialism
in 1936 , the Congress leaders took examples from the Constitution of the Soviet Union , which inspired the fundamental duties of citizens as a means of
collective patriotic responsibility for national interests and challenges . Task of developing a constitution for the nation was undertaken by the Constituent
Assembly of India , composing of elected representatives . The Constituent Assembly first met on 9 December 1946 under the presidency of Dr. Sachidanand later
Dr. Rajendra Prasad was made its president . While members of Congress composed of a large majority , Congress leaders appointed persons from diverse political
backgrounds to responsibilities of developing the constitution and national laws . Notably , Bhimrao Ramji Ambedkar became the chairperson of the drafting
committee , while Jawaharlal Nehru and Sardar Vallabhbhai Patel became chairpersons of committees and sub-committees responsible for different subjects .
</item 3>

<item 4>
United States two-dollar bill
Declaration of the Rights of Man and of the Citizen ( 1789 ) Presidency Inaugural Address ( 1801 1805 ) Act Prohibiting Importation of Slaves Louisiana Purchase
Lewis and Clark Expedition Corps of Discovery timeline Empire of Liberty Red River Expedition Pike Expedition Cumberland Road Embargo Act of 1807 Chesapeake --
Leopard affair Non-Intercourse Act of 1809 First Barbary War Native American policy Marbury v. Madison West Point Military Academy State of the Union Addresses
( texts 1801 1802 1805 ) Cabinet Federal judicial appointments Other noted accomplishments Early life and career Founder , University of Virginia history Land
Ordinance of 1784 Northwest Ordinance 1787 Anti-Administration party Democratic - Republican Party Jeffersonian democracy First Party System republicanism Plan
for Establishing Uniformity in the Coinage , Weights ,
</item 4>

<item 5>
Cyrus Cylinder
121 ( author unknown ) ; Jump up ^ Damien Kingsbury , Human Rights in Asia : A Reassessment of the Asian Values Debate ( Macmillan , 2008 ) page 21 ; Sabine C.
Carey , The Politics of Human Rights : The Quest for Dignity ( 2010 ) p 19 ; Paul Gordon Lauren , The Evolution of International Human Rights ( 2003 ) Page 11 ;
Willem Adriaan Veenhoven , Case Studies on Human Rights and Fundamental Freedoms : A World Survey : Volume 1 ( 1975 ) Page 244 Jump up ^ Decolonisation ,
Globalisation : Language - in - Education Policy and Practice , Peter W. Martin , p. 99 Jump up ^ Talbott , W.J. Which Rights Should be Universal ? , p. 40 .
Oxford University Press US , 2005 . ISBN 978 - 0 - 19 - 517347 - 5 Jump up ^ Abtahi , pp. 1 -- 38 . Jump up ^ Cited in Shabani , p.
</item 5>

<item 6>
Fundamental rights in India
They are covered in Part III ( Articles 12 to 35 ) of Indian constitution . Contents ( hide ) 1 Genesis 2 Significance and characteristics 3 Right to equality 4
Right to freedom 5 Right against exploitation 6 Right to freedom of religion 7 Right to life 8 Cultural and Educational rights 9 Right to constitutional
remedies 10 Right to Privacy 11 Critical analysis 12 Amendments 13 Fundamental rights not sacrosanct 13.1 Validity of Article 31B 13.2 Amendment to Article 31C
13.3 Right to property 13.4 Right to education 14 See also 15 References 16 Footnotes Genesis ( edit ) The development of constitutionally guaranteed
fundamental human rights in India was inspired by historical examples such as England 's Bill of Rights ( 1689 ) , the United States Bill of Rights ( approved
on 17 September 1787 , final ratification on 15 December 1791 ) and France 's Declaration of the Rights of Man ( created during the revolution of 1789 , and
ratified on 26 August 1789 ) .
</item 6>

<item 7>
Fundamental rights in India
These include individual rights common to most liberal democracies , such as equality before law freedom of speech and expression , religious and cultural
freedom and peaceful assembly , freedom to practice religion , and the right to constitutional remedies for the protection of civil rights by means of writs
such as habeas corpus , Mandamus , Prohibition , Certiorari and Quo Warranto . Violation of these rights result in punishments as prescribed in the Indian Penal
Code or other special laws , subject to discretion of the judiciary . The Fundamental Rights are defined as basic human freedoms that every Indian citizen has
the right to enjoy for a proper and harmonious development of personality . These rights universally apply to all citizens , irrespective of race , place of
birth , religion , caste or gender . Though the rights conferred by the constitution other than fundamental rights are equally valid and their enforcement in
case of violation shall be secured from the judiciary in a time consuming legal process . However , in case of fundamental rights violation , Supreme court of
India can be approached directly for ultimate justice per Article 32 . The Rights have their origins in many sources , including England 's Bill of Rights , the
United States Bill of Rights and France 's Declaration of the Rights of Man .
</item 7>

<item 8>
United States Bill of Rights
wikipedia.org/w/index.php?title=United_States_Bill_of_Rights&oldid=838149973 '' Categories : 1st United States Congress 1791 in American politics 1791 in
American law Amendments to the United States Constitution American Enlightenment George Mason History of the United States ( 1789 -- 1849 ) James Madison
National human rights instruments Official documents of the United States Presidency of George Washington United States Constitution Hidden categories :
Subscription required using via Pages containing links to subscription - only content Wikipedia indefinitely semi-protected pages Wikipedia indefinitely move -
protected pages Good articles Use mdy dates from January 2017 Articles containing potentially dated statements from 2016 All articles containing potentially
dated statements Articles with Encyclopædia Britannica links Articles with Project Gutenberg links Articles with LibriVox links Wikipedia articles with VIAF
identifiers Wikipedia articles with LCCN identifiers Wikipedia articles with GND identifiers Talk View source Contents About Wikipedia Wikibooks Wikiquote
Wikisource Languages Azərbaycanca Беларуская Български Català Čeština Deutsch Eesti Ελληνικά Español Esperanto فارسی Français
</item 8>

<item 9>
United States Bill of Rights
1776 Virginia Declaration of Rights `` All men are created equal '' Life , Liberty and the pursuit of Happiness Freedom of the press Freedom of religion Consent
of the governed Baseless search and seizure Cruel and unusual punishment Speedy trial 1776 Virginia Constitution 1785 Mount Vernon Conference 1787
Constitutional Convention Virginia Ratifying Convention Co-father , United States Bill of Rights history Founding Father Writings inspired 1789 Declaration of
the Rights of Man and of the Citizen ( France ) 1789 United States Bill of Rights Life Chopawamsic plantation Gunston Hall On slavery Ohio Company Legacy George
Mason Memorial George Mason University George Mason Stadium George Mason Memorial Bridge George Mason High School 18 - cent postage stamp Related Age of
Enlightenment American Enlightenment American Revolution patriots Wilson v. Mason Hollin Hall Woodbridge plantation Mason 's Island Family George Mason V ( son
) William Mason ( son ) Thomson Mason ( son ) John Mason ( son ) Thomas Mason ( son ) George Mason III ( father ) Thomson Mason ( brother ) George Mason II (
grandfather ) VIAF : 186307101 LCCN : n83073936 GND : 4187279 - 4 Retrieved from `` https://en.wikipedia.
</item 9>

<item 10>
United States Bill of Rights
There might have been a federal Constitution without Madison but certainly no Bill of Rights . '' ( hide ) Approval of the Bill of Rights in Congress and the
States Seventeen Articles Approved by the House August 24 , 1789 Twelve Articles Approved by the Senate September 9 , 1789 Twelve Articles Approved by Congress
September 25 , 1789 Ratification Status First Article : After the first enumeration , required by the first Article of the Constitution , there shall be one
Representative for every thirty thousand , until the number shall amount to one hundred , after which the proportion shall be so regulated by Congress , that
there shall be not less than one hundred Representatives , nor less than one Representative for every forty thousand persons , until the number of
Representatives shall amount to two hundred , after which the proportion shall be so regulated by Congress , that there shall not be less than two hundred
Representatives , nor less than one Representative for every fifty thousand persons .
</item 10>

<item 11>
United States Bill of Rights
Natural - born citizen Necessary and Proper New States No Religious Test Oath or Affirmation Origination Petition Postal Presentment Privileges and Immunities
Privileges or Immunities Recess appointment Recommendation Self - Incrimination Speech or Debate Speedy Trial State of the Union Supremacy Suspension Take Care
Takings Taxing and Spending Territorial Title of Nobility Treaty Trial by Jury Vesting Vicinage War Powers List of clauses Interpretation Concurrent powers
Constitutional law Criminal procedure Criminal sentencing Dormant Commerce Clause Enumerated powers Equal footing Executive privilege Incorporation of the Bill
of Rights Judicial review Nondelegation doctrine Preemption Saxbe fix Separation of church and state Separation of powers Taxation power Unitary executive
theory Display and legacy National Archives Charters of Freedom Rotunda Independence Mall Constitution Day Constitution Gardens National Constitution Center
Scene at the Signing of the Constitution ( painting ) A More Perfect Union ( film ) Worldwide influence US Government Portal Law Portal Wikipedia book United
States articles History By event Timeline of U.S.
</item 11>

<item 12>
United States Bill of Rights
Constitution , and crafted to address the objections raised by Anti-Federalists , the Bill of Rights amendments add to the Constitution specific guarantees of
personal freedoms and rights , clear limitations on the government 's power in judicial and other proceedings , and explicit declarations that all powers not
specifically delegated to Congress by the Constitution are reserved for the states or the people . The concepts codified in these amendments are built upon
those found in several earlier documents , including the Virginia Declaration of Rights and the English Bill of Rights , along with earlier documents such as
Magna Carta ( 1215 ) . In practice , the amendments had little impact on judgments by the courts for the first 150 years after ratification . On June 8 , 1789 ,
Representative James Madison introduced nine amendments to the Constitution in the House of Representatives . Among his recommendations Madison proposed opening
up the Constitution and inserting specific rights limiting the power of Congress in Article One , Section 9 . Seven of these limitations would become part of
the ten ratified Bill of Rights amendments .
</item 12>

<item 13>
United States Bill of Rights
In 1991 , the Virginia copy of the Bill of Rights toured the country in honor of its bicentennial , visiting the capitals of all fifty states . See also United
States portal Law portal Human rights portal Anti-Federalism Constitutionalism in the United States Four Freedoms Institute of Bill of Rights Law Patients ' (
bill of ) rights Second Bill of Rights Substantive due process Taxpayer Bill of Rights Virginia Statute for Religious Freedom We Hold These Truths References
Notes Jump up ^ Probably Robert Yates Citations ^ Jump up to : `` The Charters of Freedom : The Bill of Rights '' . Washington D.C. : National Archives and
Records Administration . Retrieved October 4 , 2015 . Jump up ^ James Madison 's Proposed Amendments to the Constitution . Annals of Congress . June 8 , 1789 .
https://www.archives.gov/legislative/resources/education/bill-of-rights/images/handout-2.pdf ^ Jump up to : The U.S. Constitution and Constitutional Law .
Britannica Educational Publishing . 2012 . pp. 105 -- 08 .
</item 13>

<item 14>
United States Bill of Rights
The Senate edited these amendments still further , making 26 changes of its own . Madison 's proposal to apply parts of the Bill of Rights to the states as well
as the federal government was eliminated , and the seventeen amendments were condensed to twelve , which were approved on September 9 , 1789 . The Senate also
eliminated the last of Madison 's proposed changes to the preamble . On September 21 , 1789 , a House -- Senate Conference Committee convened to resolve the
numerous differences between the two Bill of Rights proposals . On September 24 , 1789 , the committee issued this report , which finalized 12 Constitutional
Amendments for House and Senate to consider . This final version was approved by joint resolution of Congress on September 25 , 1789 , to be forwarded to the
states on September 28 . By the time the debates and legislative maneuvering that went into crafting the Bill of Rights amendments was done , many personal
opinions had shifted . A number of Federalists came out in support , thus silencing the Anti-Federalists ' most effective critique .
</item 14>

<item 15>
United States Bill of Rights
Bordewich , Fergus M. The First Congress : How James Madison , George Washington , and a Group of Extraordinary Men Invented the Government ( 2016 ) on 1789 --
1791 . Cogan , Neil H. ( 2015 ) . The Complete Bill of Rights : The Drafts , Debates , Sources , and Origins . Second edition . New York : Oxford University
Press . Schwartz , Bernard ( 1992 ) . The great rights of mankind : a history of the American Bill of Rights . Rowman & Littlefield . ISBN 978 - 0 - 945612 - 28
- 5 -- via Google Books . Smith , Rich ( 2007 ) . The Bill of Rights : Defining Our Freedoms . ABDO . ISBN 978 - 1 - 59928 - 913 - 7 -- via Google Books . Stair
, Nancy L. ( 2003 ) . The Bill of Rights : a primary source investigation into the first ten amendments of the Constitution . The Rosen Publishing Group . p. 53
.
</item 15>

<item 16>
United States Bill of Rights
`` American Indians and the Constitution '' . Encyclopedia of the American Constitution . -- via HighBeam Research ( subscription required ) . Retrieved July 16
, 2013 . Jump up ^ `` Primary Documents in American History '' , Library of Congress ^ Jump up to : Jeffrey Jowell and Jonathan Cooper ( 2002 ) . Understanding
Human Rights Principles . Oxford and Portland , Oregon : Hart Publishing . p. 180 . ISBN 9781847313157 . Retrieved 16 March 2017 . ^ Jump up to : Loveland , Ian
( 2002 ) . `` Chapter 18 -- Human Rights I : Traditional Perspectives '' . Constitutional Law , Administrative Law , and Human Rights : A Critical Introduction
( Seventh ed . ) . London : Oxford University Press . p. 559 . ISBN 9780198709039 . Retrieved 16 March 2017 . ^ Jump up to : Jayawickrama , Nihal ( 2002 ) . The
Judicial Application of Human Rights Law : National , Regional and International Jurisprudence . Cambridge : Cambridge University Press . p.
</item 16>

<item 17>
Democratic-Republican Party
Olive Branch Petition ( 1775 ) Declaration of the Causes and Necessity of Taking Up Arms ( 1775 ) 1776 Declaration of Independence Committee of Five authored
physical history `` All men are created equal '' `` Life , Liberty , and the pursuit of Happiness '' `` Consent of the governed '' 1786 Virginia Statute for
Religious Freedom freedom of religion French Revolution Co-author , Declaration of the Rights of Man and of the Citizen ( 1789 ) Presidency Inaugural Address (
1801 1805 ) Act Prohibiting Importation of Slaves Louisiana Purchase Lewis and Clark Expedition Corps of Discovery timeline Empire of Liberty Red River
Expedition Pike Expedition Cumberland Road Embargo Act of 1807 Chesapeake -- Leopard affair Non-Intercourse Act of 1809 First Barbary War Native American policy
Marbury v. Madison West Point Military Academy State of the Union Addresses ( texts 1801 1802 1805 ) Cabinet Federal judicial appointments Other noted
accomplishments Early life and career Founder , University of Virginia history Land Ordinance of 1784 Northwest Ordinance 1787 Anti-Administration party
Democratic - Republican Party Jeffersonian democracy First Party System republicanism Plan for Establishing Uniformity in the Coinage ,
</item 17>

<item 18>
Cyrus Cylinder
Pahlavi Iranian government 's view ( edit ) Cyrus Cylinder at the center of the official emblem of 2,500 year celebration of the Persian Empire at Pahlavi
Iranian imperial era The Cyrus Cylinder was dubbed the `` first declaration of human rights '' by the pre-Revolution Iranian government , a reading prominently
advanced by Shah Mohammed Reza Pahlavi , in a 1967 book , The White Revolution of Iran . The Shah identified Cyrus as a key figure in government ideology and
associated his government with the Achaemenids . He wrote that `` the history of our empire began with the famous declaration of Cyrus , which , for its
advocacy of humane principles , justice and liberty , must be considered one of the most remarkable documents in the history of mankind . '' The Shah described
Cyrus as the first ruler in history to give his subjects `` freedom of opinion and other basic rights '' . In 1968 , the Shah opened the first United Nations
Conference on Human Rights in Tehran by saying that the Cyrus Cylinder was the precursor to the modern Universal Declaration of Human Rights .
</item 18>

<item 19>
United States Bill of Rights
Ashland , Ohio : The Ashbrook Center at Ashland University . Retrieved June 23 , 2014 . ^ Jump up to : Labunski , p. 198 . Jump up ^ Labunski , p. 199 . ^ Jump
up to : Madison introduced `` amendments culled mainly from state constitutions and state ratifying convention proposals , especially Virginia 's . '' Levy , p.
35 Jump up ^ Virginia Declaration of Rights . Library of Congress . Accessed July 12 , 2013 . Jump up ^ Ellis , p. 210 . Jump up ^ Ellis , p. 212 . Jump up ^
Gordon Lloyd . `` Madison 's Speech Proposing Amendments to the Constitution , June 8 , 1789 '' . TeachingAmericanHistory.org . Ashland , Ohio : The Ashbrook
Center at Ashland University . Retrieved June 23 , 2014 . Jump up ^ Labunski , pp. 203 -- 205 . Jump up ^ Labunski , p. 215 . Jump up ^ Labunski , p. 201 .
</item 19>

<item 20>
United States Bill of Rights
Several sought to protect individual personal rights by limiting various Constitutional powers of Congress . Like Washington , Madison urged Congress to keep
the revision to the Constitution `` a moderate one '' , limited to protecting individual rights . Madison was deeply read in the history of government and used
a range of sources in composing the amendments . The English Magna Carta of 1215 inspired the right to petition and to trial by jury , for example , while the
English Bill of Rights of 1689 provided an early precedent for the right to keep and bear arms ( although this applied only to Protestants ) and prohibited
cruel and unusual punishment . The greatest influence on Madison 's text , however , was existing state constitutions . Many of his amendments , including his
proposed new preamble , were based on the Virginia Declaration of Rights drafted by Anti-Federalist George Mason in 1776 . To reduce future opposition to
ratification , Madison also looked for recommendations shared by many states . He did provide one , however , that no state had requested : `` No state shall
violate the equal rights of conscience , or the freedom of the press , or the trial by jury in criminal cases . ''
</item 20>
=== END ITEM id=78f67244e3e60d86 ===

=== ITEM id=93d47e7e23184cbb ===
Gold sentences and facts:
Sentence 0: Because the states were preexisting political entities , the U.S. Constitution did not need to define or explain federalism in any one section but it often mentions the rights and responsibilities of state governments and state officials in relation to the federal government . The federal government has certain express powers ( also called enumerated powers ) which are powers spelled out in the Constitution , including the right to levy taxes , declare war , and regulate interstate and foreign commerce . In addition , the Necessary and Proper Clause gives the federal government the implied power to pass any law `` necessary and proper '' for the execution of its express powers . Other powers -- the reserved powers -- are reserved to the people or the states . The power delegated to the federal government was significantly expanded by the Supreme Court decision in McCulloch v. Maryland ( 1819 ) , amendments to the Constitution following the Civil War , and by some later amendments -- as well as the overall claim of the Civil War , that the states were legally subject to the final dictates of the federal government .
  Fact 0.0: The states were preexisting political entities.
  Fact 0.1: The U.S. Constitution did not need to define or explain federalism in any one section, because the states were preexisting political entities.
  Fact 0.2: The U.S. Constitution often mentions the rights and responsibilities of state governments and state officials in relation to the federal government.
  Fact 0.3: The federal government has certain express powers, also called enumerated powers.
  Fact 0.4: Express powers are powers spelled out in the Constitution.
  Fact 0.5: The federal government's express powers include the right to levy taxes.
  Fact 0.6: The federal government's express powers include the right to declare war.
  Fact 0.7: The federal government's express powers include the right to regulate interstate commerce.
  Fact 0.8: The federal government's express powers include the right to regulate foreign commerce.
  Fact 0.9: The Necessary and Proper Clause gives the federal government the implied power to pass any law 'necessary and proper' for the execution of its express powers.
  Fact 0.10: Other powers, the reserved powers, are reserved to the people or the states.
  Fact 0.11: The Supreme Court decision in McCulloch v. Maryland (1819) significantly expanded the power delegated to the federal government.
  Fact 0.12: Amendments to the Constitution following the Civil War significantly expanded the power delegated to the federal government.
  Fact 0.13: Some later amendments to the Constitution significantly expanded the power delegated to the federal government.
  Fact 0.14: The overall claim of the Civil War, that the states were legally subject to the final dictates of the federal government, significantly expanded the power delegated to the federal government.

Retrieved items:
<item 1>
Federalism
- J. Proudhon , The Principle of Federation , 1863 . A Comparative Bibliography : Regulatory Competition on Corporate Law A Rhetoric for Ratification : The
Argument of the Federalist and its Impact on Constitutional Interpretation Brainstorming National ( in French ) Teaching about Federalism in the United States -
From the Education Resources Information Center Clearinghouse for Social Studies / Social Science Education Bloomington , Indiana . An Ottawa , Ontario , Canada
- based international organization for federal countries that share best practices among countries with that system of government Tenth Amendment Center
Federalism and States Rights in the U.S. BackStory Radio episode on the origins and current status of Federalism Constitutional law scholar Hester Lessard
discusses Vancouver 's Downtown Eastside and jurisdictional justice McGill University ,
</item 1>

<item 2>
Federalism
they are already constitutional , parliamentary , and administratively modernized states ) . European vs. American federalism ( edit ) Main articles : Federal
Europe and Federalism in the United States In Europe , `` Federalist '' is sometimes used to describe those who favor a common federal government , with
distributed power at regional , national and supranational levels . Most European federalists want this development to continue within the European Union .
European federalism originated in post-war Europe ; one of the more important initiatives was Winston Churchill 's speech in Zürich in 1946 . In the United
States , federalism originally referred to belief in a stronger central government . When the U.S. Constitution was being drafted , the Federalist Party
supported a stronger central government , while `` Anti-Federalists '' wanted a weaker central government . This is very different from the modern usage of ``
federalism '' in Europe and the United States . The distinction stems from the fact that `` federalism '' is situated in the middle of the political spectrum
between a confederacy and a unitary state . The U.S.
</item 2>

<item 3>
Federalism
This was reaffirmed by the Tenth Amendment to the United States Constitution , which reserves all powers and rights that are not delegated to the Federal
Government as left to the States and to the people . Bicameralism ( edit ) The structures of most federal governments incorporate mechanisms to protect the
rights of component states . One method , known as ' intrastate federalism ' , is to directly represent the governments of component states in federal political
institutions . Where a federation has a bicameral legislature the upper house is often used to represent the component states while the lower house represents
the people of the nation as a whole . A federal upper house may be based on a special scheme of apportionment , as is the case in the senates of the United
States and Australia , where each state is represented by an equal number of senators irrespective of the size of its population .
</item 3>

<item 4>
Federalism
In 1995 the Supreme Court rejected the Gun - Free School Zones Act in the Lopez decision , and also rejected the civil remedy portion of the Violence Against
Women Act of 1994 in the United States v. Morrison decision . Recently , the Commerce Clause was interpreted to include marijuana laws in the Gonzales v. Raich
decision . Dual federalism holds that the federal government and the state governments are co-equals , each sovereign . However , since the Civil War Era , the
national courts often interpret the federal government as the final judge of its own powers under dual federalism . The establishment of Native American
governments ( which are separate and distinct from state and federal government ) exercising limited powers of sovereignty , has given rise to the concept of ``
bi-federalism . '' Venezuela ( edit ) The Federal War ended in 1863 with the signing of the Treaty of Coche by both the centralist government of the time and
the Federal Forces . The United States of Venezuela were subsequently incorporated under a `` Federation of Sovereign States '' upon principles borrowed from
the Articles of Confederation of the United States of America .
</item 4>

<item 5>
Federalism
American government has evolved from a system of dual federalism to one of associative federalism . In `` Federalist No. 46 , '' James Madison asserted that the
states and national government `` are in fact but different agents and trustees of the people , constituted with different powers . '' Alexander Hamilton ,
writing in `` Federalist No. 28 , '' suggested that both levels of government would exercise authority to the citizens ' benefit : `` If their ( the peoples ' )
rights are invaded by either , they can make use of the other as the instrument of redress . '' ( 1 ) The United States is composed of fifty self - governing
states and several territories . Because the states were preexisting political entities , the U.S. Constitution did not need to define or explain federalism in
any one section but it often mentions the rights and responsibilities of state governments and state officials in relation to the federal government . The
federal government has certain express powers ( also called enumerated powers ) which are powers spelled out in the Constitution , including the right to levy
taxes , declare war , and regulate interstate and foreign commerce .
</item 5>

<item 6>
Federalism
Its distinctive feature , exemplified in the founding example of modern federalism by the United States of America under the Constitution of 1787 , is a
relationship of parity between the two levels of government established . It can thus be defined as a form of government in which there is a division of powers
between two levels of government of equal status . Federalism differs from confederalism , in which the general level of government is subordinate to the
regional level , and from devolution within a unitary state , in which the regional level of government is subordinate to the general level . It represents the
central form in the pathway of regional integration or separation , bounded on the less integrated side by confederalism and on the more integrated side by
devolution within a unitary state . Leading examples of the federation or federal state include the United States , Canada , Brazil , Germany , Switzerland ,
Argentina , Australia and India . Some also today characterize the European Union as the pioneering example of federalism in a multi-state setting , in a
concept termed the federal union of states . Contents ( hide ) 1 Overview 1.1 Explanations for adoption of federalist systems 2 European vs.
</item 6>

<item 7>
Federalism
Jump up ^ See Law , John ( 2013 ) , p. 104 . http://www.on-federalism.eu/attachments/169_download.pdf This author identifies two distinct federal forms , where
before only one was known , based upon whether sovereignty ( conceived in its core meaning of ultimate authority ) resides in the whole ( in one people ) or in
the parts ( in many peoples ) . This is determined by the absence or presence of a right of secession for the parts . The structures are termed , respectively ,
the federal state ( or federation ) and the federal union of states ( or federal union ) . Jump up ^ Madison , James , Hamilton , Alexander and Jay , John (
1987 ) The Federalist Papers , Penguin , Harmondsworth , p. 259 . Jump up ^ Law , John ( 2012 ) ' Sense on Federalism ' , in Political Quarterly , Vol. 83 , No.
3 , p. 544 .
</item 7>

<item 8>
Federalism
The U.S. Constitution was written as a reaction to the Articles of Confederation , under which the United States was a loose confederation with a weak central
government . In contrast , Europe has a greater history of unitary states than North America , thus European `` federalism '' argues for a weaker central
government , relative to a unitary state . The modern American usage of the word is much closer to the European sense . As the power of the Federal government
has increased , some people have perceived a much more unitary state than they believe the Founding Fathers intended . Most people politically advocating ``
federalism '' in the United States argue in favor of limiting the powers of the federal government , especially the judiciary ( see Federalist Society , New
Federalism ) . In Canada , federalism typically implies opposition to sovereigntist movements ( most commonly Quebec separatism ) . The governments of Argentina
, Australia , Brazil , India , and Mexico , among others , are also organized along federalist principles . Federalism may encompass as few as two or three
internal divisions , as is the case in Belgium or Bosnia and Herzegovina .
</item 8>

<item 9>
Federalism
The federalists , on the other hand , argued that it was impossible to list all the rights , and those that were not listed could be easily overlooked because
they were not in the official bill of rights . Rather , rights in specific cases were to be decided by the judicial system of courts . After the American Civil
War , the federal government increased greatly in influence on everyday life and in size relative to the state governments . Reasons included the need to
regulate businesses and industries that span state borders , attempts to secure civil rights , and the provision of social services . The federal government
acquired no substantial new powers until the acceptance by the Supreme Court of the Sherman Anti-Trust Act . From 1938 until 1995 , the U.S. Supreme Court did
not invalidate any federal statute as exceeding Congress ' power under the Commerce Clause . Most actions by the federal government can find some legal support
among the express powers , such as the Commerce Clause , whose applicability has been narrowed by the Supreme Court in recent years .
</item 9>

<item 10>
Federalism
See also ( edit ) Consociationalism Cooperative federalism Democratic World Federalists Federal Union Layer cake federalism Pillarisation States ' rights Union
of Utrecht World Federalist Movement Notes and references ( edit ) Jump up ^ In 1946 , scholar Kenneth Wheare observed that the two levels of government in the
US were ' co-equally supreme ' . In this he echoed the perspective of the founding fathers , James Madison in Federalist 39 having seen the several states as
forming ' distinct and independent portions of the supremacy ' in relation to the general government . Wheare , Kenneth ( 1946 ) Federal Government , Oxford
University Press , London , pp. 10 - 15 . Madison , James , Hamilton , Alexander and Jay , John ( 1987 ) The Federalist Papers , Penguin , Harmondsworth , p.
258 . Jump up ^ Law , John ( 2013 ) ' How Can We Define Federalism ? ' , in Perspectives on Federalism , Vol. 5 , No. 3 , pp. E105 - 6 .
</item 10>
=== END ITEM id=93d47e7e23184cbb ===
