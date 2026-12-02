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

=== ITEM id=62e20e2aab0a91b3 ===
Gold sentences and facts:
Sentence 0: In episode 3 , `` Hugs Can Be Deceiving '' , Suzanne 's backstory is revealed via a flashback . She was adopted by white parents and raised in the suburbs , but her mental instability alienated her classmates and their parents alike . Her adoptive mother pushed her to excel at everything she did to prove that she was as good as everyone else ; ironically , the constant pressure only made Suzanne 's psychological problems worse . In the same episode , it is revealed that Suzanne had run outside and knocked Chapman unconscious after Chapman had beaten Tiffany `` Pennsatucky '' Doggett ( Taryn Manning ) unconscious at the end of season 1 .
  Fact 0.0: In episode 3, titled 'Hugs Can Be Deceiving', Suzanne's backstory is revealed via a flashback.
  Fact 0.1: Suzanne was adopted by white parents.
  Fact 0.2: Suzanne was raised in the suburbs.
  Fact 0.3: Suzanne's mental instability alienated her classmates.
  Fact 0.4: Suzanne's mental instability alienated her classmates' parents.
  Fact 0.5: Suzanne's adoptive mother pushed her to excel at everything she did, to prove she was as good as everyone else.
  Fact 0.6: Ironically, the constant pressure from Suzanne's adoptive mother made Suzanne's psychological problems worse.
  Fact 0.7: In the same episode, it is revealed that Suzanne had run outside.
  Fact 0.8: In the same episode, Suzanne knocked Chapman unconscious.
  Fact 0.9: Suzanne knocked Chapman unconscious after Chapman had beaten Tiffany 'Pennsatucky' Doggett (Taryn Manning) unconscious.
  Fact 0.10: Chapman beat Doggett unconscious at the end of season 1.

Retrieved items:
<item 1>
Crazy Eyes (character)
In the season finale , Suzanne assists Poussey and Taystee in caring for Brook Soso , whom they discover unconscious from a drug overdose , and develops a
closer bond with Maureen in the final scene , owing to a misunderstanding over a turtle that bites Maureen 's foot . Season 4 ( edit ) In season 4 it is
revealed that Suzanne 's crime was kidnapping and accidental manslaughter of a child she grew friendly with while working as a store greeter . Believing that
she and the boy were simply being friends , she did not realize the implications of her actions when she came across him playing in the park and invited him to
her apartment for ice cream and video games . The boy went willingly , but soon became frightened and wanted to call his dad . While Suzanne is out of the room
preparing for what she plans as more fun , he calls 911 . Suzanne becomes agitated as she tells him that 911 should only be called when there is an emergency .
The child panics and tries to get away . He goes onto the fire escape and falls to his death . It is mentioned that she took a plea deal .
</item 1>

<item 2>
Suzanne “Crazy Eyes” Warren, played by Uzo Aduba in *Orange Is the New Black*, is intelligent and imaginative but socially isolated and emotionally volatile.
Longing for friendship, she becomes fixated on Piper, then is manipulated by Vee; later she writes a popular science-fiction erotica series and dates Maureen
Kukudio. Her imprisonment stems from accidentally causing a child’s death after inviting him home, unaware he was frightened. Aduba won Emmy awards for both
comedy and
</item 2>

<item 3>
Anne (TV series)
) Netflix original series Current Since 2013 House of Cards Orange Is the New Black Since 2014 BoJack Horseman Since 2015 Unbreakable Kimmy Schmidt Chef 's
Table Daredevil Grace and Frankie Residue Sense8 Club de Cuervos Project Mc Dinotrux Narcos Master of None Jessica Jones F Is for Family Making a Murderer Real
Rob Since 2016 Degrassi : Next Class Fuller House Lego Friends : The Power of Friendship Flaked Lost & Found Music Studios The Ranch Kong : King of the Apes
Marseille Voltron : Legendary Defender Word Party World of Winx Stranger Things Home : Adventures with Tip & Oh Last Chance U Beat Bugs Ask the StoryBots
Kulipari : An Army of Frogs Easy Luke Cage Skylanders Academy The Crown 3 % Luna Petunia The OA Travelers Trollhunters Since 2017 One Day at a Time A Series of
Unfortunate Events Frontier Santa Clarita Diet Abstract : The Art of Design Ultimate Beastmaster Legend Quest Buddy Thunderstruck Iron Fist Julie 's Greenroom
Ingobernable 13 Reasons Why Mystery Science Theater 3000 : The Return Bill Nye Saves the World Dear White People Cable Girls Spirit Riding Free Anne with an E
</item 3>

<item 4>
Crazy Eyes (character)
In season two , episode three ( `` Hugs Can Be Deceiving '' ) , Eden Wiggins , and Taliyah Whitaker portray the 10 - year - old and 5 - year - old versions of
Warren . Throughout the first two seasons , it is shown that Warren aspires `` to be included '' and `` to make friends and be valued '' . The character is
known for her bantu knots , an awkward grin , and her crazy eyes . Storylines ( edit ) This section needs additional citations for verification . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( June 2017 ) ( Learn how and when to remove
this template message ) Season 1 ( edit ) Suzanne is fixated on Piper Chapman ( Taylor Schilling ) at the beginning of the season . When Chapman , who has
offended prison matriarch Red ( Kate Mulgrew ) , seems hopelessly isolated , Suzanne is the only inmate not too intimidated to help her . She helps Chapman by
getting jalapeños , so she can put them in a medicinal lotion for Red 's sore back , and Red forgives Chapman .
</item 4>

<item 5>
Crazy Eyes (character)
`` Orange Is the New Black Reveals Crazy Eyes ' Tragic Crime '' . ENews . Retrieved 18 September 2017 . Jump up ^ Meltzer , Tom ( December 17 , 2013 ) . `` The
best TV of 2013 : No 6 -- Orange is the New Black ( Netflix ) : The US prison drama -- Netflix 's most - watched show of the year -- is a binge - watcher 's
dream : moreish and full of surprises '' . The Guardian . Retrieved October 5 , 2014 . Jump up ^ Jancelewicz , Chris ( July 3 , 2014 ) . `` Orange Is The New
Black Review : Time Behind Bars Should n't Be This Fun '' . The Huffington Post Canada . Retrieved October 6 , 2014 . Jump up ^ `` Primetime Emmy Awards 2014 :
The winners list '' . CNN . August 26 , 2014 . Retrieved September 4 , 2014 . Jump up ^ `` The International Press Academy Announces Nominations For The 18th
Annual Satellite Awards '' . PR Newswire .
</item 5>

<item 6>
Crazy Eyes (character)
Jump up ^ Schaefer , Megan ( June 3 , 2014 ) . `` ' Orange Is The New Black ' Season 1 Recap : Everything To Know Before The Season 2 Premiere '' .
International Business Times . Retrieved September 6 , 2014 . Jump up ^ Foster , Lewis ( June 19 , 2014 ) . `` Visual Summary : Orange Is The New Black Season 1
'' . Paste . Retrieved September 6 , 2014 . Jump up ^ O'Sullivan , Erin ( August 14 , 2013 ) . `` Orange Is The New Black : Uzo Aduba ( Suzanne Warren )
Promoted To Series Regular '' . Access Hollywood . Retrieved September 6 , 2014 . Jump up ^ Henderson , Danielle ( August 16 , 2013 ) . `` Orange Is the New
Black Episode Nine Recap : We Finally Experience the SHU '' . Vulture . Retrieved September 6 , 2014 . Jump up ^ `` Orange is the New Black Season 1 Episode 9 :
F * cksgiving : Episode Cast & Crew '' . TV.com .
</item 6>

<item 7>
Crazy Eyes (character)
September 17 , 2017 . Retrieved September 20 , 2017 . ( hide ) Orange Is the New Black Characters Piper Chapman Alex Vause Crazy Eyes Nicky Nichols Tiffany
Doggett Lorna Morello Miss Rosa Poussey Washington Seasons `` Lesbian Request Denied '' 5 Related Piper Kerman Orange Is the New Black : My Year in a Women 's
Prison `` You 've Got Time '' Retrieved from `` https://en.wikipedia.org/w/index.php?title=Crazy_Eyes_(character)&oldid=814872296 '' Categories : Orange Is the
New Black characters Fictional adoptees Fictional African - American people Fictional characters introduced in 2013 Fictional criminals Fictional lesbians
Fictional prison escapees Fictional writers Fictional LGBT characters in television Fictional inmates in American federal prisons Hidden categories : Use mdy
dates from September 2016 Articles needing additional references from June 2017 All articles needing additional references Talk Contents About Wikipedia Türkçe
Edit links This page was last edited on 11 December 2017 , at 12 : 19 . About Wikipedia
</item 7>

<item 8>
Crazy Eyes (character)
Eventually , she turns to new prison counsellor Berdie Rogers 's drama class . There , she begins writing a surrealistic science - fiction erotica series called
`` The Time Hump Chronicles '' which , although considered obscene and strange by both Rogers and Taystee , becomes an instant hit amongst the inmates .
Although they prove to be therapeutic for her mental health , Suzanne becomes stressed and irritated with the constant harassment by the other inmates for more
material , the persistent ideas that are being floated past her and the fan - fiction that is left at her bunk or lying around . Soon , some of the extracts
find their way into the hands of the COs , resulting in Officer Donaldson being mocked by both his colleagues and the inmates alike upon the realization that he
is the inspiration for one of the characters . This leads to Rogers ' suspension . Meanwhile , Suzanne is taken by surprise when she discovers that one of her
more prolific fans , Maureen Kukudio , is actually interested in her romantically . Suzanne seeks advice from Lorna about how to respond ; she admits she finds
Maureen attractive , but she has never had a girlfriend before and subsequently feels she must back away from a sexual liaison .
</item 8>

<item 9>
Law & Order: Special Victims Unit (season 19)
They soon discover that she was the victim of a nasty cyberbullying attack from her fellow peers and best friend ( Madison Pettis ) . When she is finally found
, she claims that she was raped by three boys from her school at a party , one being one of her best friends . The case goes well , until the victim becomes
reluctant to testify , due to hatred and bullying from her peers , and Benson must convince her to testify . Meanwhile , Sheila Porter attempts to challenge
Benson 's parenting skills as a mother , which infuriates Benson . Episode inspired by the events in the Netflix web series 13 Reasons Why . 415 5 ``
Complicated '' Tricia Brock Céline C. Robinson October 25 , 2017 ( 2017 - 10 - 25 ) 1905 5.81 A young woman ( Ily Ray ) who has been missing for ten years is
suddenly found and the cold case into her disappearance is reopened by the Special Victims Unit . However , the detectives become suspicious of her story when
several things do n't match up and the detectives soon discover a disturbing cold secret kept in the family .
</item 9>

<item 10>
Crazy Eyes (character)
Deadline.com . Retrieved September 5 , 2014 . Jump up ^ Kohan , Jenji ( writer / creator ) ; Herrmann , Tara ( producer ) ; Burley , Mark ( producer ) ( May 13
, 2014 ) . Orange Is the New Black : Season 1 -- `` I Was n't Ready '' audio commentary ( Blu - ray ) . Lionsgate . Event occurs at 37 : 00 -- 37 : 30 . Jump up
^ `` Uzo Aduba '' . Internet Movie Database . Retrieved June 12 , 2015 . Jump up ^ `` Orange is the New Black Season 2 Episode 3 : Hugs Can Be Deceiving '' .
TV.com . Retrieved September 5 , 2014 . Jump up ^ Potts , Kimberly ( June 18 , 2014 ) . `` The 10 Best ' Orange Is the New Black ' Character Backstories '' .
Yahoo ! TV . Retrieved September 5 , 2014 . Jump up ^ White , Chelsea F.C. ( October 2 , 2013 ) . `` Spot the difference !
</item 10>

<item 11>
Crazy Eyes (character)
Suzanne gives a statement to prison officials confessing to the attack , but inmate counselor Sam Healy ( Michael J. Harney ) produces evidence that exonerates
her . When she realizes that Vee used her , she breaks into tears . In episode 3 , `` Hugs Can Be Deceiving '' , Suzanne 's backstory is revealed via a
flashback . She was adopted by white parents and raised in the suburbs , but her mental instability alienated her classmates and their parents alike . Her
adoptive mother pushed her to excel at everything she did to prove that she was as good as everyone else ; ironically , the constant pressure only made Suzanne
's psychological problems worse . In the same episode , it is revealed that Suzanne had run outside and knocked Chapman unconscious after Chapman had beaten
Tiffany `` Pennsatucky '' Doggett ( Taryn Manning ) unconscious at the end of season 1 . Season 3 ( edit ) In season 3 , Taystee has her hands full trying to
control Suzanne , who is still grieving Vee 's death and is unstable , prone to losing her temper and constantly fighting with Poussey .
</item 11>

<item 12>
Crazy Eyes (character)
( October 2 , 2013 ) . `` Spot the difference ! Orange Is The New Black star Taylor Schilling brings the real Piper Chapman as her red carpet date '' . Daily
Mail . Retrieved October 4 , 2014 . Jump up ^ Fitzgerald , Sean ( June 23 , 2014 ) . `` ' Orange is the New Black ' : Meet Crazy Eyes '' . Toronto Sun .
Retrieved October 23 , 2014 . Jump up ^ Leopold , Todd ( June 6 , 2014 ) . `` ' Orange is the New Black ' : Five things to expect from season 2 '' . CNN .
Retrieved September 6 , 2014 . Jump up ^ Hooton , Christopher ( June 4 , 2014 ) . `` Orange Is The New Black : Season 1 recap ahead of the new episodes '' . The
Independent . Retrieved September 6 , 2014 . Jump up ^ Schaefer , Megan ( June 3 , 2014 ) .
</item 12>

<item 13>
Crazy Eyes (character)
It is mentioned that she took a plea deal . When the inmates take advantage of a temporary lack of security and enjoy the nearby lake and woods , Kukudio
insists that she and Suzanne run away together . Suzanne refuses and their relationship becomes rocky . In `` People Persons , CO Humphrey commands the two of
them to fight . Suzanne rejects this but Maureen , who wants to fight , provokes her by launching into a stream of insults . Suzanne fully retaliates by
throwing Maureen to the ground and beating her repeatedly , until the Dominicans pull her off . This fight leads her to extreme guilt and a wish to punish
herself . She demonstrates this especially when a peaceful protest in the jail cafeteria turns into a chaotic scene and Poussey Washington dies by suffocation .
Whilst the inmates grieve over her death , Suzanne believes that Poussey is alive and tries numerous times to suffocate herself . Finally , she is sent to
Medical and is placed in a bed next to Kukudio . Season 5 ( edit ) In season five , Suzanne continues to recover from her injuries and also goes out of her way
to help Maureen , whose injuries are severe .
</item 13>

<item 14>
Crazy Eyes (character)
Suzanne nicknames Chapman `` Dandelion '' , because of her blonde hair and puts in a request to become Chapman 's bunkmate . Nonetheless , Chapman resists her
advances . As a result , Suzanne urinates on the floor in Chapman 's bunk quarters . In episode 9 , `` Fucksgiving '' , her white adoptive parents , Pat and
Dennis Warren , are introduced . Season 2 ( edit ) As she rebounds from her unrequited love for Chapman , Suzanne is befriended by veteran inmate Yvonne `` Vee
'' Parker ( Lorraine Toussaint ) as Vee develops her powerbase in the prison . Vee takes advantage of Suzanne 's desperation for affection , and Suzanne becomes
Vee 's fanatically loyal right - hand woman . Suzanne serves Vee as muscle , even beating up her friend Poussey Washington ( Samira Wiley ) on Vee 's orders .
When Vee attacks prison matriarch Galina `` Red '' Reznikov ( Kate Mulgrew ) and puts her in the hospital ward , she manipulates Suzanne into believing that she
committed the crime .
</item 14>

<item 15>
Crazy Eyes (character)
Crazy Eyes ( character ) - wikipedia Crazy Eyes ( character ) Jump to : navigation , search Suzanne `` Crazy Eyes '' Warren Orange Is the New Black character
Uzo Aduba as Suzanne `` Crazy Eyes '' Warren in a promotional poster for season 2 of Orange Is the New Black First appearance `` I Was n't Ready '' Season 1 ,
episode 1 July 11 , 2013 Portrayed by Uzo Aduba Eden Wiggins ( at age 10 ) Taliyah Whitaker ( at age 5 ) Information Significant other ( s ) Maureen Kukudio (
ex-girlfriend ) Parents Pat and Dennis Warren Suzanne `` Crazy Eyes '' Warren is a fictional character played by Uzo Aduba on the Netflix series Orange Is the
New Black . Warren is portrayed as intelligent , but lacking in social skills , and prone to spiral into emotional outbursts when agitated . The character is
the only role that has received Emmy Award recognition both in the comedy and drama genres from the same show and only the second character to earn Emmy
recognition in both genres .
</item 15>

<item 16>
Crazy Eyes (character)
She continues to believe that Poussey 's spirit is trying to talk to her and performs a seance on the spot in the cafeteria where Poussey died . Lorna and Nicky
take over the dispensation of meds ; Lorna refuses to give Suzanne hers , pressuring her to believe she no longer needs them . As a result , Suzanne 's grasp on
reality soon spirals out of control , especially when she tears down fiberboard in the dorm ceiling , trying to find `` heaven '' . Cindy intervenes but , not
knowing the correct prescriptions , feeds Suzanne lithium instead . Suzanne becomes catatonic but is subsequently revived by an epipen . Critical commentary (
edit ) According to Tom Meltzer of The Guardian , `` Shakespeare - quoting loner ' Crazy Eyes ' invites pity , shock , reproach and belly - laughs in equal
measure . '' The Huffington Post Canada entertainment editor Chris Jancelewicz , noted that after the first six episodes of season two , he was impressed by
this appropriately nicknamed character : `` Girl is crazy , and Aduba is genuinely frightening in the role .
</item 16>

<item 17>
Crazy Eyes (character)
TV.com . Retrieved September 6 , 2014 . Jump up ^ Reed , Alex ( July 22 , 2014 ) . `` ' Orange Is the New Black ' Star Uzo Aduba on ' Crazy Eyes ' : ' People
Underestimate Her ' ( Video ) '' . The Wrap . Retrieved September 6 , 2014 . Jump up ^ Surette , Tim . `` Orange Is the New Black Season 2 Review , Part 2 (
Episodes 7 - 13 ) : Fight the Power '' . TV.com . Retrieved September 6 , 2014 . Jump up ^ Surette , Tim . `` Orange Is the New Black Season 2 Review , Part 1 (
Episodes 1 -- 6 ) : Conflict Over Community '' . TV.com . Retrieved September 6 , 2014 . Jump up ^
http://www.bustle.com/articles/90452-who-is-crazy-eyes-love-interest-on-orange-is-the-new-black-emily-althaus-character-has Jump up ^ Harnick , Chris ( June 18
, 2016 ) .
</item 17>

<item 18>
Crazy Eyes (character)
She also earned a nomination at the 46th NAACP Image Awards for Outstanding Actress in a Comedy Series . Aduba 's season 3 performance earned another
Outstanding Performance by a Female Actor in a Comedy Series win for the 22nd Screen Actors Guild Awards . She earned a second nomination for Outstanding
Actress in a Comedy Series at the 47th NAACP Image Awards . She also earned a Best Supporting Actress -- Series , Miniseries or Television Film at the 73rd
Golden Globe Awards . At the 69th Primetime Emmy Awards , Aduba was again nominated for the Primetime Emmy Award for Outstanding Supporting Actress in a Drama
Series . See also ( edit ) List of Orange Is the New Black characters References ( edit ) Jump up ^ Andreeva , Nellie ( August 8 , 2013 ) . `` Uzo Aduba Upped
To Regular On ' Orange Is The New Black ' , Steven Culp In ' Revolution ' '' . Deadline.com . Retrieved September 5 , 2014 .
</item 18>

<item 19>
Slasher (TV series)
5 years ago , when Talvinder is discovered to be still alive , she apologizes to Susan and begs for her help while Dawn demands to know what to do next , so
Susan panics and runs away . In the present , Susan is dragged by her hair by the parka - clad person to a spot where her eyes are gouged out with a broken pipe
and her neck is snapped . Juliet is shocked awake when she discovers Wren in her room , though he had come to stand watch over her through the night . Mark and
Kiera discover Susan 's body . Two years ago , when Andi tried to talk to Susan , Susan says that the reason she seems so together is that she pretends that
Talvinder 's death never happened , dismissing Andi 's concerns about living with the consequences as ' some of us have more to regret than others ' . 11 ``
Saint Sebastian '' Felipe Rodriguez James Hurst October 17 , 2017 ( 2017 - 10 - 17 ) Three years ago , Antoine , Renee and her girlfriend are going home after a
night out .
</item 19>

<item 20>
Anne (TV series)
The Return Bill Nye Saves the World Dear White People Cable Girls Spirit Riding Free Anne with an E El Chapo Free Rein GLOW Castlevania Friends from College
Ozark The Worst Witch Atypical True and the Rainbow Kingdom Greenhouse Academy The Confession Tapes American Vandal Neo Yokio Jack Whitehall : Travels with My
Father Big Mouth The Magic School Bus Rides Again Suburra Mindhunter Super Monsters Cuando conocí al Chapo : La historia de Kate del Castillo Beyond Stranger
Things Blazing Transfer Student The Punisher Shot in the Dark Stretch Armstrong and the Flex Fighters She 's Gotta Have It Dark Wormwood The Toys That Made Us
Since 2018 The End of the F * * * ing World My Next Guest Needs No Introduction with David Letterman Trolls : The Beat Goes On ! Llama Llama The New Legends of
Monkey Altered Carbon Dirty Money Queer Eye First Team : Juventus The Joel McHale Show with Joel McHale Ugly Delicious B : The Beginning Flint Town Girls
Incarcerated A.I.C.O. - Incarnation - Nailed It !
</item 20>
=== END ITEM id=62e20e2aab0a91b3 ===

=== ITEM id=0d278acd90d6b1c4 ===
Gold sentences and facts:
Sentence 0: The nineteenth season of Law & Order : Special Victims Unit premiered on September 27 , 2017 .
  Fact 0.0: The nineteenth season of Law & Order: Special Victims Unit premiered.
  Fact 0.1: The nineteenth season of Law & Order: Special Victims Unit premiered on September 27, 2017.

Retrieved items:
<item 1>
Law & Order: Special Victims Unit
The show also briefly ran on Syfy in 2006 . International broadcast ( edit ) In Australia , Law & Order : SVU airs on Network Ten and Australia 's cable channel
Universal Channel ( formerly aired on TV1 which ceased to broadcast in December 2013 ) . In the UK `` Law & Order : SVU '' originally aired on the Hallmark
Channel ( which in 2012 became the Universal Channel ) with a terrestrial TV airing on Channel 5 in 2016 which then switched to Five USA . The UK is two and
half weeks behind the US . In Brazil , Law & Order : SVU also airs on Universal Channel , with weekdays episodes from past seasons and simultaneously , two
episodes after the original airing in the US . Law & Order : SVU is broadcast at 9.30 pm on Tuesdays on TV3 in New Zealand . Series 18 premiered on 11 April
2017 . References ( edit ) Notes ( edit ) Jump up ^ SVU Writers Room ( @ SVUWritersRoom ) ( 7 July 2016 ) . `` First cast read - through of # SVUSeason18 '' (
Tweet ) -- via Twitter .
</item 1>

<item 2>
Law & Order: Special Victims Unit
Jump up ^ Ausiello , Michael ( April 11 , 2011 ) . `` Scoop : NBC Taps New Law & Order : SVU Boss '' . TVLine . Jump up ^ Littleton , Cynthia ( March 13 , 2015
) . `` ' Law & Order : SVU ' Showrunner Warren Leight Sets Overall Deal with Sony TV ( EXCLUSIVE ) '' . Variety . Retrieved May 11 , 2015 . Jump up ^ Stanhope ,
Kate ( March 10 , 2016 ) . `` ' Law & Order : SVU ' Taps Flagship Series Vet as New Showrunner '' . The Hollywood Reporter . Retrieved March 20 , 2016 . Jump up
^ Andreeva , Nellie ( May 12 , 2017 ) . `` ' Law & Order : SVU ' Showrunner Rick Eid to Run ' Chicago P.D. ' Next Season '' . Deadline.com . Retrieved May 13 ,
2017 . Jump up ^ Otterson , Joe ( May 25 , 2017 ) .
</item 2>

<item 3>
Law & Order: Special Victims Unit
; least in Colorado and Utah '' . Note : Each U.S. network television season starts in late September and ends in late May ( with the exception of the second
and tenth season ) , which coincides with the completion of May sweeps . Season Time slot ( ET ) Episodes First aired Last aired TV season Rank Viewers ( in
millions ) Date Viewers ( in millions ) Date Viewers ( in millions ) Monday 9 : 00 pm ( Episodes 1 -- 9 ) Friday 10 : 00 pm ( Episodes 10 -- 22 ) 22 September
20 , 1999 ( 1999 - 09 - 20 ) 18.43 May 19 , 2000 ( 2000 - 05 - 19 ) 15.11 1999 -- 2000 No. 33 12.18 Friday 10 : 00 pm 21 October 20 , 2000 ( 2000 - 10 - 20 )
13.20 May 11 , 2001 ( 2001 - 05 - 11 ) 15.06 2000 -- 01 No.
</item 3>

<item 4>
Law & Order: Special Victims Unit
The first episode , `` Payback '' , premiered on NBC on September 20 , 1999 . Executive producers ( edit ) Executive producer Neal Baer left Law & Order : SVU
as showrunner at the end of season twelve , after eleven years ( seasons 2 -- 12 ) on the show , in order to sign a three - year deal with CBS Studios . Baer
was replaced by former Law & Order : Criminal Intent showrunner Warren Leight . In March 2015 , it was announced that Warren Leight signed a three - year deal
with Sony Pictures Television , that will allow him to work on SVU one more season , its seventeenth . Leight joined the show in season thirteen . It was
announced on March 10 , 2016 that original Law & Order veteran producer Rick Eid would take Leight 's place as showrunner starting in season 18 . Creator Dick
Wolf commented to The Hollywood Reporter , `` I 'm extremely pleased that Rick had decided to rejoin the family and hope that he will be here for years to come
. ''
</item 4>

<item 5>
Law & Order: Special Victims Unit
ET for the first nine episodes , from September 20 through November 29 , 1999 . It was then shifted to Friday nights at 10 p.m. ET on January 7 , 2000 , and
remained in that time slot through the end of season four on May 16 , 2003 . Beginning with the season five premiere on September 23 , 2003 , SVU moved to
Tuesday nights at 10 : 00 p.m. ET . NBC airs repeats on Saturday nights at varying times and previous episodes are shown on the USA Network on varying days in
marathon blocks With the season eleven premiere on September 23 , 2009 , the series vacated its Tuesday 10 p.m. ET slot because NBC began a prime - time
weeknight Jay Leno series . The new time slot became Wednesday nights at 9 : 00 p.m. ET on NBC , with CTV still airing SVU on Tuesdays at 10 : 00 in Canada .
After the 2010 Winter Olympics on March 3 , 2010 , the time slot for SVU changed again to Wednesdays at 10 p.m.
</item 5>

<item 6>
Law & Order: Special Victims Unit
2017 ( 2017 - 09 - 27 ) TBA TBA TBA Reception ( edit ) U.S. television Ratings ( edit ) Law & Order : Special Victims Unit premiered on Monday , September 20 ,
1999 . After nine episodes , the show was moved to Friday nights , where it found its audience and following its first and second seasons became a Top 20 -
overall show , overcoming the `` Friday night death slot '' phenomenon . Beginning with the season five , the show aired on Tuesdays to compete with CBS '
Judging Amy and ABC 's NYPD Blue . In its later years , Law & Order : Special Victims Unit consistently outperformed Law & Order in the Nielsen ratings for
first run episodes until the latter 's cancellation in 2010 . In 2016 , a New York Times study of the 50 TV shows with the most Facebook Likes found that SVU 's
popularity was `` atypical : generally slightly more popular in rural areas and the Black Belt , but largely restricted to the eastern half of the country . It
's most popular in Albany , N.Y. ; least in Colorado and Utah '' .
</item 6>

<item 7>
Law & Order: Special Victims Unit
On May 12 , 2017 , the series was renewed for a nineteenth season , which premiered on September 27 , 2017 . As of January 17 , 2018 , Law & Order : Special
Victims Unit has aired 421 original episodes . Contents ( hide ) 1 Production 1.1 History and development 1.1. 1 Executive producers 1.2 Filming 1.3 Broadcast
history 1.4 Russian adaptation 2 Casting 2.1 Salaries 3 Cast and characters 4 Series overview 5 Episodes 6 Reception 6.1 U.S. television ratings 6.2 Awards and
honors 7 Broadcast and streaming 7.1 Syndication 8 International broadcast 9 References 9.1 Notes 9.2 Bibliography 10 External links Production ( edit ) History
and development ( edit ) The idea for Law & Order : Special . Victims Unit originated with the 1986 `` preppie murder '' case of Robert Chambers , who strangled
Jennifer Levin , a woman he dated whom he later killed during what he claimed was consensual `` rough sex '' in Manhattan 's Central Park .
</item 7>

<item 8>
Law & Order: Special Victims Unit
During post-production of season 18 , following the announcement that SVU was renewed for a nineteenth season , it was revealed that Rick Eid departed the
series . He will be taking over another Dick Wolf / NBC series . Chicago P.D. It was announced on May 25 , 2017 that original Law & Order and Law & Order :
Criminal Intent showrunner Michael S. Chernuchin would be reprising his role starting on season nineteen . Chernuchin was also co-creator and executive
producing showrunner of Chicago Justice , another Wolf - related show that was canceled by NBC at the end of the 2016 -- 17 TV season . Filming ( edit ) SVU
shooting on location in Central Park at night Many exterior scenes of Law & Order : Special Victims Unit are filmed on location in New York City , Wolf 's
hometown , throughout all five of New York City 's boroughs . As the NYPD encounters varied law enforcement challenges on a daily basis , the backdrop provides
the writers a supply of ideal locations from which to choose . Fort Lee , New Jersey served as the filming location for Detective Elliot Stabler 's residence in
Queens , New York .
</item 8>

<item 9>
Law & Order: Special Victims Unit
1999 ( 1999 - 09 - 20 ) -- present Chronology Related shows Law & Order franchise External links Website Law & Order : Special Victims Unit ( often abbreviated
to Law & Order : SVU or just SVU ) is an American police procedural , legal , crime drama television series set in New York City , where it is also primarily
produced . In the style of the original Law & Order , episodes are often `` ripped from the headlines '' or loosely based on real crimes that have received
media attention . Created by Dick Wolf , the series premiered on NBC on September 20 , 1999 , as the second series in Wolf 's successful Law & Order franchise .
Law & Order : Special Victims Unit has been nominated for and won numerous awards , including the 2006 Emmy for Outstanding Lead Actress in a Drama Series for
Mariska Hargitay , the first , and to date only , Emmy to be received by a regular on any Law & Order series . It is the current longest running scripted
non-animated U.S.
</item 9>

<item 10>
Law & Order: Special Victims Unit
ET , where it stayed until the twelfth season . In the 12th season , SVU moved back to 9 : 00 p.m. to lead in the newest Law & Order spinoff , Law & Order : LA
, until it was pulled from the network in January 2011 to be retooled . SVU moved back to 10 : 00 p.m. on January 12 , 2011 , until the end of the 13th season .
With season 14 , SVU moved back to 9 : 00 p.m. after a two - hour season premiere event on September 26 , 2012 , a position the show has held since . Russian
adaptation ( edit ) In 2007 , the Russian production company Studio 2B purchased the rights to create an adaptation of Law & Order : Special Victims Unit for
Russian television . Titled Закон и порядок : отдел оперативных расследований ( Law & Order : Division of Field Investigation ) , the series stars Alisa Bogart
as Major Olga Bobrova .
</item 10>
=== END ITEM id=0d278acd90d6b1c4 ===

=== ITEM id=eeb13c3b9c299c9f ===
Gold sentences and facts:
Sentence 0: The coastline of the island consists of a combination of long beaches , dunes , red sandstone cliffs , salt water marshes and numerous bays and harbours . The beaches , dunes and sandstone cliffs consist of sedimentary rock and other material with a high iron concentration which oxidizes upon exposure to the air . The geological properties of a white silica sand found at Basin Head are unique in the province ; the sand grains cause a scrubbing noise as they rub against each other when walked on . Large dune fields on the north shore can be found on barrier islands at the entrances to various bays and harbours . The magnificent sand dunes at Greenwich are of particular significance . The shifting , parabolic dune system is home to a variety of birds and rare plants and is also a site of significant archeological interest .
  Fact 0.0: The coastline of the island consists of a combination of long beaches, dunes, red sandstone cliffs, salt water marshes, and numerous bays and harbours.
  Fact 0.1: The beaches, dunes, and sandstone cliffs consist of sedimentary rock and other material with a high iron concentration.
  Fact 0.2: That iron concentration oxidizes upon exposure to air.
  Fact 0.3: The geological properties of a white silica sand found at Basin Head are unique in the province.
  Fact 0.4: The sand grains at Basin Head cause a scrubbing noise as they rub against each other when walked on.
  Fact 0.5: Large dune fields on the north shore can be found on barrier islands at the entrances to various bays and harbours.
  Fact 0.6: The magnificent sand dunes at Greenwich are of particular significance.
  Fact 0.7: The shifting, parabolic dune system at Greenwich is home to a variety of birds and rare plants.
  Fact 0.8: The shifting, parabolic dune system at Greenwich is also a site of significant archeological interest.

Retrieved items:
<item 1>
Geography of Prince Edward Island
32,174 ) Demographics Population 139,407 ( 2008 ) Pop . density 24.53 / km ( 63.53 / sq mi ) Ethnic groups Scottish ( 38.0 % ) , English ( 28.7 % ) , Irish (
27.9 % ) , French ( 21.3 % ) , German ( 4.0 % ) , and Dutch ( 3.1 % ) Prince Edward Island 's geography is mostly pastoral with red soil , white sand , and
scattered communities . Known as the `` Garden of the Gulf '' , the island is located in the Gulf of Saint Lawrence north of Nova Scotia and east of New
Brunswick , with which it forms the Northumberland Strait . PEI consists of the capital city Charlottetown , as well as urban towns Cornwall and Stratford and a
developing urban fringe . A smaller urban area surrounds Summerside Harbor , situated on the southern shore 40 kilometers west of Charlottetown Harbor , and
consists primarily of the city of Summerside . As with all natural harbors on the island , Charlottetown and Summerside harbors are created by rias .
</item 1>

<item 2>
Geography of Prince Edward Island
The geological properties of a white silica sand found at Basin Head are unique in the province ; the sand grains cause a scrubbing noise as they rub against
each other when walked on . Large dune fields on the north shore can be found on barrier islands at the entrances to various bays and harbours . The magnificent
sand dunes at Greenwich are of particular significance . The shifting , parabolic dune system is home to a variety of birds and rare plants and is also a site
of significant archeological interest .
</item 2>

<item 3>
Geography of Prince Edward Island
Geography of Prince Edward Island - wikipedia Geography of Prince Edward Island Jump to : navigation , search This article contains wording that promotes the
subject in a subjective manner without imparting real information . Please remove or replace such wording and instead of making proclamations about a subject 's
importance , use facts and attribution to demonstrate that importance . ( August 2017 ) ( Learn how and when to remove this template message ) Prince Edward
Island The coast of Prince Edward Island around Cavendish Geography Location Gulf of Saint Lawrence Area 5,683.91 km ( 2,194.57 sq mi ) Highest elevation 152 m
( 499 ft ) Administration Canada Province Prince Edward Island Largest settlement Charlottetown ( pop . 32,174 ) Demographics Population 139,407 ( 2008 ) Pop .
</item 3>

<item 4>
God Save the Queen
Cook Islands ( N.Z. ) Easter Island ( Chile ) French Polynesia ( France ) Guam ( U.S. ) Hawaii ( U.S. ) New Caledonia ( France ) Niue ( N.Z. ) Northern Mariana
Islands ( U.S. ) Pitcairn Islands ( U.K. ) Tokelau ( N.Z. ) United States Minor Outlying Islands ( U.S. ) Wallis and Futuna ( France ) Former anthems Marshall
Islands ( 1977 -- 91 ) Federated States of Micronesia ( 1979 -- 91 ) Canadian royal symbols Royal Arms of Canada Royal standards Great Seal of Canada St.
</item 4>

<item 5>
On the Origin of Species
The coastal sea life of the Atlantic and Pacific sides of Central America had almost no species in common even though the Isthmus of Panama was only a few miles
wide . His explanation was a combination of migration and descent with modification . He went on to say : `` On this principle of inheritance with modification
, we can understand how it is that sections of genera , whole genera , and even families are confined to the same areas , as is so commonly and notoriously the
case . '' Darwin explained how a volcanic island formed a few hundred miles from a continent might be colonised by a few species from that continent . These
species would become modified over time , but would still be related to species found on the continent , and Darwin observed that this was a common pattern .
Darwin discussed ways that species could be dispersed across oceans to colonise islands , many of which he had investigated experimentally . Chapter XII
continues the discussion of biogeography . After a brief discussion of freshwater species , it returns to oceanic islands and their peculiarities ; for example
on some islands roles played by mammals on continents were played by other animals such as flightless birds or reptiles .
</item 5>

<item 6>
Ring of Fire
Donbass Sloboda Ukraine Sambia Peninsula Amber Coast Curonian Spit Izyum Trail Lithuania Minor Nemunas Delta Baltic Baltic Sea Vyborg Bay Karelia East Karelia
Karelian Isthmus Lokhaniemi Southeastern Balkans Aegean Islands Gulf of Chania North Caucasus Greater Caucasus Kabardia European Russia Southern Russia Central
Baltic Baltic Sea Alpine states Alpide belt Mitteleuropa Visegrád Group West Benelux Low Countries Northwest British Isles English Channel Channel Islands
Cotentin Peninsula Normandy Brittany Gulf of Lion Iberia Al - Andalus Baetic System Pyrenees Alpide belt South Italian Peninsula Insular Italy Tuscan
Archipelago Aegadian Islands Iberia Al - Andalus Baetic System Gibraltar Arc Southeastern Mediterranean Crimea Alpide belt Germanic Celtic Slavic countries
Uralic European Plain Eurasian Steppe Pontic -- Caspian steppe Wild Fields Pannonian Basin Great Hungarian Plain Little Hungarian Plain Eastern Slovak Lowland
Regions of North America Canada Eastern Canada Western Canada Canadian Prairies Central Canada Northern Canada Atlantic Canada The Maritimes French Canada
English Canada Acadia Acadian Peninsula Quebec City -- Windsor Corridor Peace River Country Cypress Hills Palliser 's Triangle Canadian Shield Interior
</item 6>

<item 7>
Geography of Prince Edward Island
( See also a list of communities in Prince Edward Island . ) The island 's landscape is pastoral : rolling hills , pristine forests , white sand beaches , ocean
coves and the famous red soil have given Prince Edward Island a reputation as a province of outstanding natural beauty . A number of laws have been passed by
the provincial government to attempt to preserve the landscape through regulation , although the lack of consistent enforcement and absence of province - wide
zoning and land - use planning has resulted in some aesthetically displeasing development in recent years . The island 's lush landscape has had a strong
bearing not only on its economy but also its culture . Author Lucy Maud Montgomery drew inspiration from the land during the late Victorian Era for the setting
of her classic novel Anne of Green Gables . Today , many of the same qualities that Montgomery and others found in the Island are enjoyed by tourists who visit
during all seasons . They enjoy a variety of leisure activities , including beaches , various golf courses , eco-tourism adventures , and simply touring the
countryside and enjoying cultural events in local communities around the island .
</item 7>

<item 8>
Sahara
e Leili Dasht - e Loot Dasht - e Margo Dasht - e Naomid Gurbantünggüt Gobi Hami Indus Valley Judaean Karakum Katpana Kharan Kumtag Kyzylkum Lop Maranjab
Muyunkum Nefud Negev Polond Ordos Qaidam Ramlat al - Sab'atayn Rub ' al Khali Russian Arctic Registan Saryesik - Atyrau Syrian Taklamakan Tengger Thal Thar
Ustyurt Plateau Wahiba Sands Australia Gibson Great Sandy Great Victoria Little Sandy Nullarbor Plain Painted Pedirka Simpson Strzelecki Sturt 's Stony Tanami
Tirari Europe Accona Bardenas Reales Błędów Cabo de Gata Deliblatska Peščara Hálendi Monegros Oleshky Oltenian Sahara Ryn Stranja Tabernas North America Alvord
Amargosa Baja California Black Rock Carcross Carson Channeled scablands Chihuahuan Colorado Escalante Forty Mile Gran Desierto de Altar Great Basin Great Salt
Lake Great Sandy Jornada del Muerto
</item 8>

<item 9>
Dead Sea
Northwest British Isles English Channel Channel Islands Cotentin Peninsula Normandy Brittany Gulf of Lion Iberia Al - Andalus Baetic System Pyrenees Alpide belt
South Italian Peninsula Insular Italy Tuscan Archipelago Aegadian Islands Iberia Al - Andalus Baetic System Gibraltar Arc Southeastern Mediterranean Crimea
Alpide belt Germanic Celtic Slavic countries Uralic European Plain Eurasian Steppe Pontic -- Caspian steppe Wild Fields Pannonian Basin Great Hungarian Plain
Little Hungarian Plain Eastern Slovak Lowland Regions of North America Northern Eastern Canada Western Canada Canadian Prairies Central Canada Northern Canada
Atlantic Canada The Maritimes French Canada English Canada Acadia Acadian Peninsula Quebec City -- Windsor Corridor Peace River Country Cypress Hills Palliser
's Triangle Canadian Shield Interior Alaska - Yukon lowland taiga Newfoundland ( island ) Vancouver Island Gulf Islands Strait of Georgia Canadian Arctic
Archipelago Labrador Peninsula Gaspé Peninsula Avalon Peninsula Bay de Verde Peninsula Brodeur Peninsula Melville Peninsula Bruce Peninsula Banks Peninsula (
Nunavut ) Cook Peninsula Gulf of Boothia Georgian Bay Hudson Bay James Bay Greenland Pacific Northwest Inland Northwest Northeast New England Mid-Atlantic
Commonwealth West Midwest Upper Midwest Mountain States Intermountain West Basin and Range Province Oregon Trail
</item 9>

<item 10>
Crown-of-thorns starfish
High - density populations were subsequently found of a number of reefs to the south of Green Island , in the Central Great Barrier Reef region Some popular
publications suggested that the whole Reef was in danger of dying : ' Requiem for the Reef ' and ' Crown of Thorns : The Death of the Barrier Reef ? ' . They
influenced and reflected some public alarm over the state and future of Great Barrier Reef . There have been a number of studies modeling the population
outbreaks on the GBR as a means to understand the phenomenon , e.g. The Australian and Queensland governments funded research and set up advisory committees
during the period of great anxiety about the nature of the starfish outbreaks on the GBR . They were regarded as not coming to terms with the unprecedented
nature and magnitude of this problem and the two references above . Many scientists were criticised for not being able to give definitive but unsubstantiated
answers . Others were more definitive in their answers Scientists were criticised for their reticence and for disagreeing on the nature and causes of the
outbreaks on the GBR , hence the publication ' Starfish Wars ' ( cf . ' Star Wars ' ) .
</item 10>

<item 11>
Succession to the British throne
Edward died childless in 1972 . Edward 's abdication was `` a demise of the Crown '' ( in the words of the Act ) , and the Duke of York , his brother who was
then next in the line , immediately succeeded to the throne and to its `` rights , privileges , and dignities '' , taking the regnal name George VI . He in turn
was succeeded in 1952 by his own elder daughter , Elizabeth II . By that time the monarch of the United Kingdom no longer reigned in the greater part of Ireland
( which had become a republic in 1949 ) , but was the monarch of a number of independent sovereign states ( Commonwealth realms ) . Commonwealth realms ( edit )
Further information : Perth Agreement Elizabeth II at her coronation in 1953 , passing to the left of the Coronation Chair Each of the Commonwealth realms has
the same person as monarch and , to maintain that arrangement , they have agreed to continue the same line of succession ; some realms do so through domestic
succession laws , while others stipulate whoever is monarch of the United Kingdom will also be monarch of that realm .
</item 11>

<item 12>
Dead Sea
Encyclopedia of world geography . Facts on File . p. 237 . ISBN 9780816072293 . Jump up ^ `` Dead Sea - Composition of Dead Sea Water '' . Archived from the
original on 2013 - 11 - 04 . ^ Jump up to : `` 5 alliances shortlisted to execute Red - Dead 's phase I '' . The Jordan Times . 27 November 2016 . Retrieved 3
December 2016 . Jump up ^ David Bridger ; Samuel Wolk ( September 1976 ) . The New Jewish Encyclopedia . Behrman House , Inc. p. 109 . ISBN 978 - 0 - 87441 -
120 - 1 . Retrieved July 25 , 2011 . It was named the `` Dead Sea '' because of the fact that no living thing can exist there , since the water is extremely
salty and bitter . Jump up ^ See bitumen and asphalt for more about asphaltite . Jump up ^ `` Springs and quicksand at the Dead Sea '' . Retrieved August 27 ,
2008 .
</item 12>

<item 13>
Geography of Prince Edward Island
See also ( edit ) Geography of Canada portal List of parks in Prince Edward Island List of islands of Prince Edward Island References ( edit ) External links (
edit ) Geography of the provinces and territories of Canada National Geography of Canada Centre of Canada Provinces British Columbia Alberta Saskatchewan
Manitoba Ontario Quebec New Brunswick Nova Scotia Prince Edward Island Newfoundland and Labrador Territories Yukon Northwest Territories Nunavut See also
Regions of Canada Islands Rivers Lakes Mountains National Parks Volcanoes Portal WikiProject Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Geography_of_Prince_Edward_Island&oldid=835998214 '' Categories : Geography of Prince Edward Island Hidden categories
: Articles with peacock terms from August 2017 All articles with peacock terms Talk Contents About Wikipedia Français Edit links This page was last edited on 12
April 2018 , at 01 : 54 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you
agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About
Wikipedia
</item 13>

<item 14>
Ring of Fire
Much of Victoria Land is mountainous , developing the eastern section of the Transantarctic Mountains , and the several scattered volcanoes include Mount
Overlord and Mount Melbourne in the northern part . Farther south are two more well - known volcanoes , Mount Discovery and Mount Morning , which are on the
coast across from Mount Erebus and Mount Terror on Ross Island . The volcanism in this area is caused by rifting along a number of rift zones increasing mainly
north - south similar to the coast . Marie Byrd Land contains the largest volcanic region in Antarctica , covering a length of almost 600 mi ( 970 km ) along
the Pacific coast . The volcanism is the result of rifting along the vast West Antarctic Rift , which extends from the base of the Antarctic Peninsula to the
surrounding area of Ross Island , and the volcanoes are found along the northern edge of the rift . Protruding up through the ice are a large number of major
shield volcanoes , including Mount Sidley , which is the highest volcano in Antarctica .
</item 14>

<item 15>
Geography of New Caledonia
Click to enlarge . New Caledonia is made up of a main island , the Grande Terre , and several smaller islands , the Belep archipelago to the north of the Grande
Terre , the Loyalty Islands to the east of the Grande Terre , the ( Isle of Pines ) to the south of the Grande Terre , the Chesterfield Islands and Bellona
Reefs further to the west . Each of these four island groups has a different geological origin : The New Caledonia archipelago , which includes Grande Terre ,
Belep , and the Île des Pins was born as a series of folds of the earth 's mantle between the Permian period ( 251 -- 299 mya ) and the Paleogene and Neogene
periods ( 1.5 -- 66 mya ) . This mantle obduction created large areas of peridotite and a bedrock rich in nickel . The Loyalty Islands , a hundred kilometers to
the east , are coral and limestone islands built on top of ancient collapsed volcanoes originating due to subduction at the Vanuatu trench .
</item 15>

<item 16>
Geography of New Caledonia
In addition to the basal angiosperm plant genus Amborella , for example , the island is home to more gymnosperm species than any other tropic landmass , with 43
of its 44 conifer species being unique to the island , which is also home to the world 's only known parasitic gymnosperm , the rootless conifer Parasitaxus
usta . Given their prehistoric appearance , the dry forests of western New Caledonia were chosen as the location for filming the first episode of the BBC
miniseries Walking with Dinosaurs , which was set in the Arizona of the late Triassic . Mineral wealth ( edit ) After a formation discovered in Oman in the
1970s , New Caledonia has the planet 's largest known outcrop of ultrabasic rock , derived not from the crust , but from an upthrust fold of the more deeply
underlying mantle of the earth . These mineral - rich rocks are a source of nickel , chromium , iron , cobalt , manganese , silver , gold , lead and copper .
</item 16>

<item 17>
Ring of Fire
Peninsula Quebec City -- Windsor Corridor Peace River Country Cypress Hills Palliser 's Triangle Canadian Shield Interior Alaska - Yukon lowland taiga
Newfoundland ( island ) Vancouver Island Gulf Islands Strait of Georgia Canadian Arctic Archipelago Labrador Peninsula Gaspé Peninsula Avalon Peninsula Bay de
Verde Peninsula Brodeur Peninsula Melville Peninsula Bruce Peninsula Banks Peninsula ( Nunavut ) Cook Peninsula Gulf of Boothia Georgian Bay Hudson Bay James
Bay Greenland United States Pacific Northwest Inland Northwest Northeast New England Mid-Atlantic Commonwealth West Midwest Upper Midwest Mountain States
Intermountain West Basin and Range Province Oregon Trail Mormon Corridor Calumet Region Southwest Old Southwest Llano Estacado Central United States Tallgrass
prairie South South Central Deep South Upland South Four Corners East Coast West Coast Gulf Coast Third Coast Coastal states Eastern United States Appalachia
Trans - Mississippi Great North Woods Great Plains Interior Plains Great Lakes Great Basin Great Basin Desert Acadia Ozarks Ark - La - Tex Waxhaws Siouxland
Twin Tiers Driftless Area Palouse Piedmont Atlantic coastal plain Outer Lands Black Dirt Region Blackstone Valley Piney Woods Rocky Mountains Mojave Desert The
Dakotas The Carolinas Shawnee Hills San Fernando Valley Tornado Alley North Coast Lost Coast Emerald Triangle San Francisco Bay
</item 17>

<item 18>
Sub-Saharan Africa
European Plain Eurasian Steppe Pontic -- Caspian steppe Wild Fields Pannonian Basin Great Hungarian Plain Little Hungarian Plain Eastern Slovak Lowland Regions
of North America Northern Eastern Canada Western Canada Canadian Prairies Central Canada Northern Canada Atlantic Canada The Maritimes French Canada English
Canada Acadia Acadian Peninsula Quebec City -- Windsor Corridor Peace River Country Cypress Hills Palliser 's Triangle Canadian Shield Interior Alaska - Yukon
lowland taiga Newfoundland ( island ) Vancouver Island Gulf Islands Strait of Georgia Canadian Arctic Archipelago Labrador Peninsula Gaspé Peninsula Avalon
Peninsula Bay de Verde Peninsula Brodeur Peninsula Melville Peninsula Bruce Peninsula Banks Peninsula ( Nunavut ) Cook Peninsula Gulf of Boothia Georgian Bay
Hudson Bay James Bay Greenland Pacific Northwest Inland Northwest Northeast New England Mid-Atlantic Commonwealth West Midwest Upper Midwest Mountain States
Intermountain West Basin and Range Province Oregon Trail Mormon Corridor Calumet Region Southwest Old Southwest Llano Estacado Central United States Tallgrass
prairie South South Central Deep South Upland South Four Corners East Coast West Coast Gulf Coast Third Coast Coastal states Eastern United States Appalachia
Trans - Mississippi Great North Woods Great Plains Interior Plains Great Lakes Great Basin Great Basin Desert Acadia Ozarks Ark - La - Tex
</item 18>

<item 19>
God Save the Queen
Edward 's Crown Royal cypher Postage stamps : Victoria , Edward VII , Edward VIII , George VI , Elizabeth II Royal anthem Loyal toast Victoria Day Queen 's
Birthday Accession Day Jubilees : Golden Jubilee of Victoria , Diamond Jubilee of Victoria , Silver Jubilee of Elizabeth II , Golden Jubilee of Elizabeth II ,
Diamond Jubilee of Elizabeth II Monuments Eponyms Royal prefix Royal patronage Awards : federal , provincial , Alberta , Manitoba , New Brunswick , Ontario ,
Saskatchewan Royal Swans VIAF : 186706449 LCCN : n82039934 GND : 4531996 - 0 BNF : cb14797947m ( data ) Retrieved from ``
https://en.wikipedia.org/w/index.php?title=God_Save_the_Queen&oldid=838438013 '' Categories : Australian patriotic songs British monarchy British patriotic
songs Canadian anthems New Zealand patriotic songs English Christian hymns Monarchy in Australia Monarchy in Canada Monarchy in New Zealand British anthems
National symbols of Anguilla National symbols of England National symbols of New Zealand National symbols of Northern Ireland National symbols of Scotland
National symbols of Wales National symbols of the United Kingdom Patriotic songs Rangers F.C. songs Royal anthems
</item 19>

<item 20>
Geography of Prince Edward Island
The highest point of land is located at Springton in Queens County ( 152 metres or 499 feet above sea level ) . Contents ( hide ) 1 Communities 2 Coastline 3
See also 4 References 5 External links Communities ( edit ) The smaller rural communities as well as the towns and villages throughout the province proudly
retain a slower - paced , old world flavor , something that factors heavily into Prince Edward Island 's popularity as a destination for relaxation . Most rural
communities on Prince Edward Island are based on small - scale agriculture , given that the size of farm properties is quite small when compared with other
areas in Canada . There is an increasing amount of industrial farming as older farm properties are consolidated and modernized . Coastline ( edit ) The
coastline of the island consists of a combination of long beaches , dunes , red sandstone cliffs , salt water marshes and numerous bays and harbours . The
beaches , dunes and sandstone cliffs consist of sedimentary rock and other material with a high iron concentration which oxidizes upon exposure to the air .
</item 20>
=== END ITEM id=eeb13c3b9c299c9f ===

=== ITEM id=c68dc701b9748000 ===
Gold sentences and facts:
Sentence 0:  He is owner and chef of "Dear.
  Fact 0.0: He is the owner of Dear.
  Fact 0.1: He is the chef of Dear.
Sentence 1:  It airs on JTBC on Mondays at 21:30 (KST) beginning November 17, 2014.
  Fact 1.0: The show airs on JTBC.
  Fact 1.1: The show airs on Mondays at 21:30 (KST).
  Fact 1.2: The show begins airing on November 17, 2014.

Retrieved items:
<item 1>
Baek Jong-won's Food Truck
Baek Jong-won's Food Truck () is a South Korean cooking-variety program which has been broadcast since August 28, 2015.

 The program is currently hosted by Baek Jong-won and Kim Sung-joo, it airs on SBS every Friday at 23:20 (KST).
</item 1>

<item 2>
3rd APAN Star Awards
The 3rd APAN Star Awards () is an awards ceremony for excellence in television in South Korea.

 It was held at the Hall of Jeongsimhwa International Cultural Center, Chungnam National University in Daejeon on November 15, 2014 and hosted by T-ara's Park
So-yeon and Kim Sung-joo.

 The nominees were chosen from 87 Korean dramas that aired from November 1, 2013 to September 2014.
</item 2>

<item 3>
A Word in Your Ear
A Word in Your Ear is a game show that originally aired BBC1 from 19 April 1993 to 14 October 1994 then on The Family Channel from 1995.

 It was hosted by Gordon Burns.

 The host presided over male and female pairs of celebrities as they participate in a few rounds of communication games.

 Celebrities appearing included Lynsey De Paul, Nick Owen, Philippa Kennedy and Bob Holness.
</item 3>

<item 4>
Ms Panda and Mr Hedgehog
Panda and Hedgehog () is a 2012 South Korean romantic comedy television series starring Lee Donghae of Super Junior and Yoon Seung-ah.

 Produced by Song Hae-sung's TV production venture Lion Fish, it aired on Channel A from August 18 to October 7, 2012 on Saturdays and Sundays at 21:55 for 16
episodes.
</item 4>

<item 5>
Open House Party
Open House Party (most of the time, shortened to OHP) is an American radio show hosted on Saturday and Sunday nights by Kannon, who also hosts the afternoon
drive slot on 102.9 Now.

 The show promotes itself as "the Biggest Party on the Planet".

 It focuses on playing contemporary hit radio (CHR) music, also known as Top 40.

 The show differentiates itself from most Top 40 because it plays a high rotation of remixes.

 Unlike most radio stations or programs, every song played on OHP is by a listener request, rather than computer systems automatically inserting songs that may
not even be popular anyways.

 The show started in 1987, and was hosted by John Garabedian from September 1987 to January 2017.

 Garabedian created the show, and hosted both Saturday and Sunday nights for a long period of time.

 Open House Party is broadcast on more than 50 stations around the world.
</item 5>

<item 6>
The Deal (2015 film)
The Deal (; lit.

 "Murder Request") is a 2015 South Korean crime thriller film directed by Son Yong-ho.
</item 6>

<item 7>
Black (TV series)
Black () is an upcoming fantasy-thriller South Korean television series starring Song Seung-heon, Go Ara, Lee El and Kim Dong-jun.

 It is set to air on OCN starting October 14, 2017 on Saturdays and Sundays at 22:20 (KST) time slot, replacing "Save Me".
</item 7>

<item 8>
Panera Bread
Panera Bread Company is an American chain of bakery-café fast casual restaurants in the United States and Canada.

 Its headquarters are in Sunset Hills, Missouri, a suburb of St. Louis, and operates as Saint Louis Bread Company in the St. Louis metropolitan area.

 Offerings include soups, salads, pasta, sandwiches, specialty drinks, and bakery items.
</item 8>

<item 9>
Ronn Owens
Ronn Owens (born Ronald Lowenstein on October 17, 1945, in New York City), is an American talk radio host.

 Owens was the sole remaining weekday talk radio host on KGO in San Francisco after KGO was reorganized as an all-news station in December 2011.
</item 9>

<item 10>
Please Take Care of My Refrigerator
Please Take Care of My Refrigerator () is a 2014 South Korean cooking-variety program starring by many chefs and celebrity guests.

 It airs on JTBC on Mondays at 21:30 (KST) beginning November 17, 2014.
</item 10>

<item 11>
The Return of Chef
"The Return of Chef" is the first episode in the tenth season of the American animated television series "South Park".

 The 140th episode of the series overall, it first aired on Comedy Central in the United States on March 22, 2006.

 The episode was the first after the departure of actor Isaac Hayes, who voiced the character Chef.

 Hayes, a Scientologist, left after a falling-out with the creators over their treatment of Scientology in the previous season's episode "Trapped in the
Closet".

 Scientology has been accused of using brainwashing techniques, and the episode portrays Chef as having been brainwashed.
</item 11>

<item 12>
Lee Donghae
Lee Dong-hae (hangul: 이동해; hanja: 李東海; born October 15, 1986) is a South Korean singer, songwriter and actor.

 He is a member of the boy band Super Junior, its subgroup Super Junior-M, and Super Junior-D&E, as well as the dance-centered group SM The Performance.

 He is one of the first four Korean artists to appear on Chinese postage stamps.
</item 12>

<item 13>
Lee Won-il
Lee Won-il (; born December 12, 1979) is a South Korean chef and television personality.

 He is currently a cast member in the variety show "Please Take Care of My Refrigerator".

 He is owner and chef of "Dear.

 bread".
</item 13>

<item 14>
Two Weeks (The Office)
"Two Weeks" is the twenty-first episode of the fifth season of the television series "The Office", and the 93rd overall episode of the series.

 It originally aired on NBC in the United States on March 26, 2009.

 In this episode, Michael, who has given his two weeks' notice to Dunder Mifflin, tries to convince others in the office to quit and join him in starting a new
paper company.

 Meanwhile, Pam spends her day trying to put together the new photocopier and becomes frustrated with her job.
</item 14>

<item 15>
Check It Out! with Dr. Steve Brule
Check It Out!

 with Dr. Steve Brule is an American sketch comedy television series that is a spin-off of "Tim and Eric Awesome Show, Great Job!

" starring John C. Reilly as Dr. Steve Brule.

 The series premiered on Cartoon Network's late night programming block, Adult Swim, on May 16, 2010.

 The program follows Brule as he examines different facets of living.

 His severe naivete and social awkwardness generally land him in embarrassing situations, though he largely remains ignorant of any embarrassment he's causing
himself.

 As the series progresses, he reveals shocking and sometimes horrifying details about his past and personal life.
</item 15>

<item 16>
Cook Representative
Cook Representative (), also known as National Chef Team, is a 2016 South Korean cooking-variety program starring Kim Sung-joo, Ahn Jung-hwan, Kang Ho-dong,
Choi Hyun-seok, Sam Kim, Lee Won-il and, , is the spin-off of "Please Take Care of My Refrigerator".

 It aired on JTBC during Wednesdays at 22:50 (KST) beginning February 17, 2016.

 The series aired its last episode August 10, 2016 after concluding the finals match of the World Championship.
</item 16>

<item 17>
Door to Door (Modern Family)
"Door to Door" is the fourth episode of the third season of the American sitcom "Modern Family", and the series' 52nd episode overall.

 "Door to Door" first aired on October 5, 2011, on ABC.

 The episode was written by Bill Wrubel and directed by Chris Koch.
</item 17>

<item 18>
The Week Show
The Week Show is a television late night talk show sketch comedy program on Bite TV in Canada.

 It originally ran from December 2008 to mid-2010.

 The show is hosted by Matt Chin and Ricky Thompson, who started on an internet late night talk show "My Show with Matt Chin" online in 2001.
</item 18>

<item 19>
Single Princesses and Blind Dates
Single Princesses and Blind Dates () is a 2010 Mainland China romance and comedy serial drama starring Taiwanese actor singer Jimmy Lin as the male lead,
Chinese actress Zhao Liang as the female lead with Taiwanese actor, singer, model Dylan Kuo as the second male lead.

 It is adapted from a popular novel of the same name.

 Filming began on April 1, 2010 in Shanghai, China and ended in June 2010.

 The series began broadcasting on Chinese channel Hunan TV from September 17, 2010 on Sunday and Saturday's at 10:30 to 11:30 with 2 episodes airing per day,
ending on October 2, 2010 with 30 episodes total.

 The series with English subtitles can also be seen on web channel Hulu.

com .
</item 19>

<item 20>
Hidden Identity (TV series)
Hidden Identity () is a 2015 South Korean television series starring Kim Bum, Park Sung-woong, Yoon So-yi and Lee Won-jong.

 It aired on tvN from June 16 to August 4, 2015 on Mondays and Tuesdays at 23:00 for 16 episodes.
</item 20>
=== END ITEM id=c68dc701b9748000 ===
