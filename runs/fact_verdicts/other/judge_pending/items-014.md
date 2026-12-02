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

=== ITEM id=9daddcacc1dc4b6c ===
Gold sentences and facts:
Sentence 0: Old Smokey is a euphemistic name given to the state prison electric chair in New Jersey, which is on display at the New Jersey State Police Museum.
  Fact 0.0: Old Smokey is a euphemistic name for the state prison electric chair in New Jersey.
  Fact 0.1: The New Jersey state prison electric chair, called Old Smokey, is on display at the New Jersey State Police Museum.
Sentence 1:  The chair's most notorious victim was Richard Hauptmann, the man executed in the chair after being found guilty of abducting and killing Charles Augustus Lindbergh, Jr. in 1932, the 20-month-old son of famous aviators Charles Lindbergh and Anne Morrow Lindbergh "(see Lindbergh kidnapping)".
  Fact 1.0: The chair's most notorious victim was Richard Hauptmann.
  Fact 1.1: Richard Hauptmann was executed in the chair.
  Fact 1.2: Richard Hauptmann was found guilty of abducting and killing Charles Augustus Lindbergh, Jr.
  Fact 1.3: The abduction and killing of Charles Augustus Lindbergh, Jr. happened in 1932.
  Fact 1.4: Charles Augustus Lindbergh, Jr. was 20 months old.
  Fact 1.5: Charles Augustus Lindbergh, Jr. was the son of famous aviators Charles Lindbergh and Anne Morrow Lindbergh.
  Fact 1.6: The case is referred to as the Lindbergh kidnapping (see Lindbergh kidnapping).
Sentence 2:  The Lindbergh kidnapping became known as "The Crime of the Century".
  Fact 2.0: The Lindbergh kidnapping became known as 'The Crime of the Century'.

Retrieved items:
<item 1>
James Poe
James Poe (October 4, 1921 – January 24, 1980) was an American film and television screenwriter.

 He is best known for his work on the movies "Around the World in 80 Days" for which he jointly won an Academy Award in 1956, "Cat on a Hot Tin Roof", "Summer
and Smoke", "Lilies of the Field", and "They Shoot Horses, Don't They?

".
</item 1>

<item 2>
Jeffrey R. MacDonald
Jeffrey Robert MacDonald (born October 12, 1943) is an American medical doctor who was convicted in 1979 of murdering his pregnant wife and two daughters in
February 1970.
</item 2>

<item 3>
Johnny Jack Nounes
Johnny Jack Nounes, also known as the "Beau Brummell of Galveston", was an organized crime boss in Galveston, Texas, United States, during the early 1900s.

 He, with one-armed George Musey, led the Downtown Gang, one of the two gangs which controlled most of the Galveston Crime Syndicate until the early 1930s.

 They fought for control of the island against the rival Beach Gang led by Ollie Quinn and Dutch Voight.

 As the prohibition era began, his gang came to be one of the dominant forces in the Galveston Crime Syndicate.

 Galveston became the main port of entry for liquor supply in Texas and many parts of the Midwest.
</item 3>

<item 4>
Old Sparky
Old Sparky is the nickname of the electric chairs in Arkansas, Connecticut, Florida, Georgia, Illinois, Kentucky, Nebraska, New York, Ohio, Oklahoma, South
Carolina, Texas, Virginia, and West Virginia.

 Old Smokey was the nickname of the electric chairs used in New Jersey, Pennsylvania, and Tennessee.
</item 4>

<item 5>
James Marcello
James J. Marcello (born December 13, 1943), also known variously as Little Jimmy, Jimmy Light and as Jimmy the Man Marcello, is an imprisoned crime boss who was
a front boss for the Chicago Outfit criminal organization in the 1980s, 1990s and early 2000s.

 Organized crime observers identified Marcello as a figurehead during that period while the organization's day-to-day operations actually were run by John “No
Nose” DiFronzo, Joseph “Joey the Clown” Lombardo, Joseph “Joe the Builder” Andriacchi and Angelo J. LaPietra.

 Marcello is the Cousin of Michael Hayes Marcello, and a cousin of Robert Urbinatti.

 He is also the father of Rocco Marcello.
</item 5>

<item 6>
Cordelia Botkin
Cordelia Botkin (1854 – March 7, 1910) was an American murderer who sent a box of poisoned candy to her ex-lover's wife.

 This was the first American prosecution for a crime which took place in two different jurisdictions, as Botkin had sent the poison from California, but it was
received in Delaware.
</item 6>

<item 7>
The Last Mile (play)
The Last Mile is a Broadway play by John Wexley that ran for 289 performances from February 13, 1930 to October 1930 at the Sam H. Harris Theatre.

 It was produced by Herman Shumlin and staged by Chester Erskine.

 It is set in the death row wing of a prison.

 The lead role of John "Killer" Mears was first played by Spencer Tracy, and it was the role that bought him to the attention of Hollywood.

 It was later played for a time by Clark Gable.

 The play was adapted into a 1932 film starring Preston Foster and into a 1959 film starring Mickey Rooney.
</item 7>

<item 8>
Edward Fitzgerald (barrister)
Edward Hamilton Fitzgerald CBE QC is an English barrister who specialises in criminal law, public law, and international human rights law.

 His work against the death penalty has led him to represent despised criminals such as: Myra Hindley, a perpetrator in the Moors murders; Mary Bell, a child
killer; Maxine Carr; Jon Venables, one of James Bulger's killers; various IRA prisoners; and Abu Hamza, the controversial Muslim cleric.

 Fitzgerald is currently the joint head of Doughty Street Chambers along with Geoffrey Robertson QC.

 Fitzgerald has been called to the Bar in a number of jurisdictions including Belize, Grenada and St Vincent, and has been granted rights of audience to appear
in cases in Hong Kong, Trinidad and Tobago, St Lucia, Bahamas, and the British Virgin Islands.

 He is also a trustee and patron of a number of charities including The Death Penalty Project and The Longford Trust.
</item 8>

<item 9>
The Big House (1930 film)
The Big House is a 1930 American Pre-Code crime drama film directed by George W. Hill, released by Metro-Goldwyn-Mayer, and starring Chester Morris, Wallace
Beery, Lewis Stone and Robert Montgomery.

 The supporting cast features Leila Hyams, George F. Marion, J. C. Nugent, Karl Dane and Tom Kennedy.

 The story and dialogue were written by Frances Marion, with additional dialogue by Joe Farnham and Martin Flavin.

 The story was inspired by a spate of prison riots in 1929 and resulting federal investigation.

 In response, George Hill wrote a twenty-seven page story treatment called "The Reign of Terror: A Story of Crime and Punishment".

 Irving Thalberg gave the go ahead for the screenplay and assigned Frances Marion to work with George Hill.
</item 9>

<item 10>
Shady Deal at Sunny Acres
"Shady Deal at Sunny Acres", starring James Garner and Jack Kelly, remains one of the most famous and widely discussed episodes of the Western comedy television
series "Maverick".

 Written by series creator Roy Huggins (teleplay) and Douglas Heyes (story) and directed by Leslie H. Martinson, this 1958 second season episode depicts gambler
Bret Maverick (James Garner) being swindled by a crooked banker (John Dehner) after depositing the proceeds from a late-night poker game.

 He then surreptitiously recruits his brother Bart Maverick (Jack Kelly) and a host of other acquaintances to mount an elaborate sting operation to recover the
money.
</item 10>

<item 11>
Criminal law in the Waite Court
Notable cases include "United States v. Cruikshank" (1875), "United States v. Reese" (1875), "Reynolds v. United States" (1878), "Wilkerson v. Utah" (1879), the
"Trade-Mark Cases" (1879), "Strauder v. West Virginia" (1880), "Pace v. Alabama" (1883), "United States v. Harris" (1883), "Ex parte Crow Dog" (1883), "Hurtado
v. California" (1884), "Clawson v. United States" (1885), "Yick Wo v. Hopkins" (1886), "United States v. Kagama" (1886), "Ker v. Illinois" (1886), and "Mugler
v. Kansas" (1887).
</item 11>

<item 12>
Sten Forshufvud
Sten Gabriel Bernhard Forshufvud (9 February 1903 – 25 June 1985) was a Swedish dentist and physician, and amateur toxicologist (expert on poisons) who
formulated and supported the controversial theory that Napoleon was assassinated by a member of his entourage while in exile.

 He wrote a book, in Swedish, about this in 1961, which was translated the following year as "Who Killed Napoleon?"

 He later published his ideas in English, in the 1983 book "Assassination At St. Helena: The Poisoning Of Napoleon Bonaparte," a book on whose authorship Ben
Weider, co-author (with David Hapgood) of the book "The Murder Of Napoleon," published the year earlier, which also advanced Forshufvud's ideas, collaborated.
</item 12>

<item 13>
Joe McGinniss
Joseph R. McGinniss, Sr. (December 9, 1942 – March 10, 2014), known as Joe McGinniss, was an American non-fiction writer and novelist.

 The author of twelve books, he first came to prominence with the best-selling "The Selling of the President 1968" which described the marketing of
then-presidential candidate Richard Nixon.

 He is popularly known for his trilogy of bestselling true crime books — "Fatal Vision", "Blind Faith" and "Cruel Doubt" — which were adapted into TV miniseries
in the 1980s and 90s.

 His last book was "The Rogue: Searching for the Real Sarah Palin", an account of Sarah Palin, the former governor of Alaska who was the 2008 Republican
vice-presidential nominee.
</item 13>

<item 14>
Old Smokey
Old Smokey is a euphemistic name given to the state prison electric chair in New Jersey, which is on display at the New Jersey State Police Museum.

 The chair's most notorious victim was Richard Hauptmann, the man executed in the chair after being found guilty of abducting and killing Charles Augustus
Lindbergh, Jr. in 1932, the 20-month-old son of famous aviators Charles Lindbergh and Anne Morrow Lindbergh "(see Lindbergh kidnapping)".
</item 14>

<item 15>
Smiley face murder theory
The Smiley face murder theory (variations include Smiley face murders, Smiley face killings, Smiley face gang, and others) is a theory advanced by two retired
New York City detectives, Kevin Gannon and Anthony Duarte, that a number of young men found dead in bodies of water across several Midwestern American states
over the last decade did not accidentally drown, as concluded by law enforcement agencies, but were victims of a serial killer or killers.

 The term "smiley face" became connected to the alleged murders when it was made public that the police had discovered graffiti depicting a smiley face near
locations where they think the killer dumped the bodies in at least a dozen of the cases.

 The response of law enforcement investigators and other experts to Gannon and Duarte's theory has been largely skeptical.
</item 15>

<item 16>
Convicted (1950 film)
Convicted is a 1950 American crime film noir directed by Henry Levin starring Glenn Ford and Broderick Crawford.

 It was the third Columbia Pictures film adaptation of the 1929 stage play "The Criminal Code" by Martin Flavin, following Howard Hawk's "The Criminal Code"
(1931) and John Brahm's "Penitentiary" (1938).
</item 16>

<item 17>
Midnight Mystery
Midnight Mystery is a 1930 American mystery film directed by George B. Seitz, from a screenplay by Beulah Marie Dix, adapted from the play, "Hawk Island", by
Howard Irving Young.

 Betty Compson starred, leading an ensemble cast which included Hugh Trevor, Lowell Sherman, Rita La Roy, Ivan Lebedeff, Raymond Hatton, June Clyde and Marcelle
Corday.
</item 17>

<item 18>
Copsi
Osulf, however, only ruled as earl until that autumn, when he was killed by an outlaw he was tracking.
</item 18>

<item 19>
Richard Hauptmann
Bruno Richard Hauptmann (November 26, 1899 – April 3, 1936) was a German-born carpenter who was convicted of the abduction and murder of the 20-month-old son of
aviator Charles Lindbergh and his wife Anne Morrow Lindbergh.

 The Lindbergh kidnapping became known as "The Crime of the Century".

 Hauptmann proclaimed his innocence to the end, but he was convicted of first degree murder and executed in 1936 in the electric chair at the New Jersey State
Prison.
</item 19>

<item 20>
The Journalist and the Murderer
The Journalist and the Murderer is a study by Janet Malcolm about the ethics of journalism, published by Alfred A. Knopf/Random House in 1990.

 It is an examination of the professional choices that shape a work of non-fiction, as well as a rumination on the morality that underpins the journalistic
enterprise.

 The journalist in question is Joe McGinniss; the murderer is the former Special Forces captain Dr. Jeffrey R. MacDonald, who became the subject of McGinniss'
1983 book "Fatal Vision".
</item 20>
=== END ITEM id=9daddcacc1dc4b6c ===

=== ITEM id=d61f1e72131326c3 ===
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
Stranger Things
The OA Travelers Trollhunters Since 2017 One Day at a Time A Series of Unfortunate Events Frontier Santa Clarita Diet Abstract : The Art of Design Ultimate
Beastmaster Legend Quest Buddy Thunderstruck Iron Fist Julie 's Greenroom Ingobernable 13 Reasons Why Mystery Science Theater 3000 : The Return Bill Nye Saves
the World Dear White People Cable Girls Spirit Riding Free Anne with an E El Chapo Free Rein GLOW Castlevania Friends from College Ozark The Worst Witch
Atypical True and the Rainbow Kingdom Disjointed Greenhouse Academy The Confession Tapes American Vandal Neo Yokio Jack Whitehall : Travels with My Father Big
Mouth The Magic School Bus Rides Again Suburra Mindhunter Super Monsters Cuando conocí al Chapo : La historia de Kate del Castillo Beyond Stranger Things
Blazing Transfer Student The Punisher Shot in the Dark Stretch Armstrong and the Flex Fighters She 's Gotta Have It Dark Wormwood The Toys That Made Us Since
2018 The End of the F * * * ing World Devilman Crybaby My Next Guest Needs No Introduction with David Letterman Trolls : The Beat Goes On ! Continuations
Arrested Development ( season 4 ,
</item 1>

<item 2>
Crazy Eyes (character)
In the season finale , Suzanne assists Poussey and Taystee in caring for Brook Soso , whom they discover unconscious from a drug overdose , and develops a
closer bond with Maureen in the final scene , owing to a misunderstanding over a turtle that bites Maureen 's foot . Season 4 ( edit ) In season 4 it is
revealed that Suzanne 's crime was kidnapping and accidental manslaughter of a child she grew friendly with while working as a store greeter . Believing that
she and the boy were simply being friends , she did not realize the implications of her actions when she came across him playing in the park and invited him to
her apartment for ice cream and video games . The boy went willingly , but soon became frightened and wanted to call his dad . While Suzanne is out of the room
preparing for what she plans as more fun , he calls 911 . Suzanne becomes agitated as she tells him that 911 should only be called when there is an emergency .
The child panics and tries to get away . He goes onto the fire escape and falls to his death . It is mentioned that she took a plea deal .
</item 2>

<item 3>
Crazy Eyes (character)
Crazy Eyes ( character ) - wikipedia Crazy Eyes ( character ) Jump to : navigation , search Suzanne `` Crazy Eyes '' Warren Orange Is the New Black character
Uzo Aduba as Suzanne `` Crazy Eyes '' Warren in a promotional poster for season 2 of Orange Is the New Black First appearance `` I Was n't Ready '' Season 1 ,
episode 1 July 11 , 2013 Portrayed by Uzo Aduba Eden Wiggins ( at age 10 ) Taliyah Whitaker ( at age 5 ) Information Significant other ( s ) Maureen Kukudio (
ex-girlfriend ) Parents Pat and Dennis Warren Suzanne `` Crazy Eyes '' Warren is a fictional character played by Uzo Aduba on the Netflix series Orange Is the
New Black . Warren is portrayed as intelligent , but lacking in social skills , and prone to spiral into emotional outbursts when agitated . The character is
the only role that has received Emmy Award recognition both in the comedy and drama genres from the same show and only the second character to earn Emmy
recognition in both genres .
</item 3>

<item 4>
Crazy Eyes (character)
She continues to believe that Poussey 's spirit is trying to talk to her and performs a seance on the spot in the cafeteria where Poussey died . Lorna and Nicky
take over the dispensation of meds ; Lorna refuses to give Suzanne hers , pressuring her to believe she no longer needs them . As a result , Suzanne 's grasp on
reality soon spirals out of control , especially when she tears down fiberboard in the dorm ceiling , trying to find `` heaven '' . Cindy intervenes but , not
knowing the correct prescriptions , feeds Suzanne lithium instead . Suzanne becomes catatonic but is subsequently revived by an epipen . Critical commentary (
edit ) According to Tom Meltzer of The Guardian , `` Shakespeare - quoting loner ' Crazy Eyes ' invites pity , shock , reproach and belly - laughs in equal
measure . '' The Huffington Post Canada entertainment editor Chris Jancelewicz , noted that after the first six episodes of season two , he was impressed by
this appropriately nicknamed character : `` Girl is crazy , and Aduba is genuinely frightening in the role .
</item 4>

<item 5>
Crazy Eyes (character)
Jump up ^ Schaefer , Megan ( June 3 , 2014 ) . `` ' Orange Is The New Black ' Season 1 Recap : Everything To Know Before The Season 2 Premiere '' .
International Business Times . Retrieved September 6 , 2014 . Jump up ^ Foster , Lewis ( June 19 , 2014 ) . `` Visual Summary : Orange Is The New Black Season 1
'' . Paste . Retrieved September 6 , 2014 . Jump up ^ O'Sullivan , Erin ( August 14 , 2013 ) . `` Orange Is The New Black : Uzo Aduba ( Suzanne Warren )
Promoted To Series Regular '' . Access Hollywood . Retrieved September 6 , 2014 . Jump up ^ Henderson , Danielle ( August 16 , 2013 ) . `` Orange Is the New
Black Episode Nine Recap : We Finally Experience the SHU '' . Vulture . Retrieved September 6 , 2014 . Jump up ^ `` Orange is the New Black Season 1 Episode 9 :
F * cksgiving : Episode Cast & Crew '' . TV.com .
</item 5>

<item 6>
Anne (TV series)
The Return Bill Nye Saves the World Dear White People Cable Girls Spirit Riding Free Anne with an E El Chapo Free Rein GLOW Castlevania Friends from College
Ozark The Worst Witch Atypical True and the Rainbow Kingdom Greenhouse Academy The Confession Tapes American Vandal Neo Yokio Jack Whitehall : Travels with My
Father Big Mouth The Magic School Bus Rides Again Suburra Mindhunter Super Monsters Cuando conocí al Chapo : La historia de Kate del Castillo Beyond Stranger
Things Blazing Transfer Student The Punisher Shot in the Dark Stretch Armstrong and the Flex Fighters She 's Gotta Have It Dark Wormwood The Toys That Made Us
Since 2018 The End of the F * * * ing World My Next Guest Needs No Introduction with David Letterman Trolls : The Beat Goes On ! Llama Llama The New Legends of
Monkey Altered Carbon Dirty Money Queer Eye First Team : Juventus The Joel McHale Show with Joel McHale Ugly Delicious B : The Beginning Flint Town Girls
Incarcerated A.I.C.O. - Incarnation - Nailed It !
</item 6>

<item 7>
Crazy Eyes (character)
`` Orange Is the New Black Reveals Crazy Eyes ' Tragic Crime '' . ENews . Retrieved 18 September 2017 . Jump up ^ Meltzer , Tom ( December 17 , 2013 ) . `` The
best TV of 2013 : No 6 -- Orange is the New Black ( Netflix ) : The US prison drama -- Netflix 's most - watched show of the year -- is a binge - watcher 's
dream : moreish and full of surprises '' . The Guardian . Retrieved October 5 , 2014 . Jump up ^ Jancelewicz , Chris ( July 3 , 2014 ) . `` Orange Is The New
Black Review : Time Behind Bars Should n't Be This Fun '' . The Huffington Post Canada . Retrieved October 6 , 2014 . Jump up ^ `` Primetime Emmy Awards 2014 :
The winners list '' . CNN . August 26 , 2014 . Retrieved September 4 , 2014 . Jump up ^ `` The International Press Academy Announces Nominations For The 18th
Annual Satellite Awards '' . PR Newswire .
</item 7>

<item 8>
Crazy Eyes (character)
Suzanne gives a statement to prison officials confessing to the attack , but inmate counselor Sam Healy ( Michael J. Harney ) produces evidence that exonerates
her . When she realizes that Vee used her , she breaks into tears . In episode 3 , `` Hugs Can Be Deceiving '' , Suzanne 's backstory is revealed via a
flashback . She was adopted by white parents and raised in the suburbs , but her mental instability alienated her classmates and their parents alike . Her
adoptive mother pushed her to excel at everything she did to prove that she was as good as everyone else ; ironically , the constant pressure only made Suzanne
's psychological problems worse . In the same episode , it is revealed that Suzanne had run outside and knocked Chapman unconscious after Chapman had beaten
Tiffany `` Pennsatucky '' Doggett ( Taryn Manning ) unconscious at the end of season 1 . Season 3 ( edit ) In season 3 , Taystee has her hands full trying to
control Suzanne , who is still grieving Vee 's death and is unstable , prone to losing her temper and constantly fighting with Poussey .
</item 8>

<item 9>
Crazy Eyes (character)
September 17 , 2017 . Retrieved September 20 , 2017 . ( hide ) Orange Is the New Black Characters Piper Chapman Alex Vause Crazy Eyes Nicky Nichols Tiffany
Doggett Lorna Morello Miss Rosa Poussey Washington Seasons `` Lesbian Request Denied '' 5 Related Piper Kerman Orange Is the New Black : My Year in a Women 's
Prison `` You 've Got Time '' Retrieved from `` https://en.wikipedia.org/w/index.php?title=Crazy_Eyes_(character)&oldid=814872296 '' Categories : Orange Is the
New Black characters Fictional adoptees Fictional African - American people Fictional characters introduced in 2013 Fictional criminals Fictional lesbians
Fictional prison escapees Fictional writers Fictional LGBT characters in television Fictional inmates in American federal prisons Hidden categories : Use mdy
dates from September 2016 Articles needing additional references from June 2017 All articles needing additional references Talk Contents About Wikipedia Türkçe
Edit links This page was last edited on 11 December 2017 , at 12 : 19 . About Wikipedia
</item 9>

<item 10>
Crazy Eyes (character)
She also earned a nomination at the 46th NAACP Image Awards for Outstanding Actress in a Comedy Series . Aduba 's season 3 performance earned another
Outstanding Performance by a Female Actor in a Comedy Series win for the 22nd Screen Actors Guild Awards . She earned a second nomination for Outstanding
Actress in a Comedy Series at the 47th NAACP Image Awards . She also earned a Best Supporting Actress -- Series , Miniseries or Television Film at the 73rd
Golden Globe Awards . At the 69th Primetime Emmy Awards , Aduba was again nominated for the Primetime Emmy Award for Outstanding Supporting Actress in a Drama
Series . See also ( edit ) List of Orange Is the New Black characters References ( edit ) Jump up ^ Andreeva , Nellie ( August 8 , 2013 ) . `` Uzo Aduba Upped
To Regular On ' Orange Is The New Black ' , Steven Culp In ' Revolution ' '' . Deadline.com . Retrieved September 5 , 2014 .
</item 10>

<item 11>
Crazy Eyes (character)
Suzanne nicknames Chapman `` Dandelion '' , because of her blonde hair and puts in a request to become Chapman 's bunkmate . Nonetheless , Chapman resists her
advances . As a result , Suzanne urinates on the floor in Chapman 's bunk quarters . In episode 9 , `` Fucksgiving '' , her white adoptive parents , Pat and
Dennis Warren , are introduced . Season 2 ( edit ) As she rebounds from her unrequited love for Chapman , Suzanne is befriended by veteran inmate Yvonne `` Vee
'' Parker ( Lorraine Toussaint ) as Vee develops her powerbase in the prison . Vee takes advantage of Suzanne 's desperation for affection , and Suzanne becomes
Vee 's fanatically loyal right - hand woman . Suzanne serves Vee as muscle , even beating up her friend Poussey Washington ( Samira Wiley ) on Vee 's orders .
When Vee attacks prison matriarch Galina `` Red '' Reznikov ( Kate Mulgrew ) and puts her in the hospital ward , she manipulates Suzanne into believing that she
committed the crime .
</item 11>

<item 12>
Krysten Ritter
The The Last International Playboy Ozzy 2008 27 Dresses Gina the goth 2008 What Happens in Vegas Kelly 2009 Glock Beretta Short film 2009 Confessions of a
Shopaholic Suze Cleath - Stuart She 's Out of My League Patty How to Make Love to a Woman Lauren 2011 Killing Bono Gloria 2011 Life Happens Kim Also writer and
co-producer 2011 Margaret Shopgirl 2012 BuzzKill Nicole 2012 Vamps Stacy Daimen 2012 Refuge Amy 2014 Listen Up Philip Melanie 2014 Veronica Mars Gia Goodman
2014 Asthma Ruby 2014 Search Party Christy 2014 Big Eyes DeAnn 2017 Hero , The The Hero Lucy Television ( edit ) Year Title Role Notes Whoopi Brynn Episode : ``
The Squatters '' One Life to Live Kay 4 episodes Law & Order Tracy Warren Episode : `` Everybody Loves Raimondo 's '' Tanner on Tanner Saleswoman 2 episodes
2005 Jonny Zero Quinn Episode : `` Pilot '' 2005 -- 2006 Veronica Mars Gia Goodman Recurring role ; 8 episodes 2006 Bedford Diaries ,
</item 12>

<item 13>
Crazy Eyes (character)
In season two , episode three ( `` Hugs Can Be Deceiving '' ) , Eden Wiggins , and Taliyah Whitaker portray the 10 - year - old and 5 - year - old versions of
Warren . Throughout the first two seasons , it is shown that Warren aspires `` to be included '' and `` to make friends and be valued '' . The character is
known for her bantu knots , an awkward grin , and her crazy eyes . Storylines ( edit ) This section needs additional citations for verification . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( June 2017 ) ( Learn how and when to remove
this template message ) Season 1 ( edit ) Suzanne is fixated on Piper Chapman ( Taylor Schilling ) at the beginning of the season . When Chapman , who has
offended prison matriarch Red ( Kate Mulgrew ) , seems hopelessly isolated , Suzanne is the only inmate not too intimidated to help her . She helps Chapman by
getting jalapeños , so she can put them in a medicinal lotion for Red 's sore back , and Red forgives Chapman .
</item 13>

<item 14>
Crazy Eyes (character)
( October 2 , 2013 ) . `` Spot the difference ! Orange Is The New Black star Taylor Schilling brings the real Piper Chapman as her red carpet date '' . Daily
Mail . Retrieved October 4 , 2014 . Jump up ^ Fitzgerald , Sean ( June 23 , 2014 ) . `` ' Orange is the New Black ' : Meet Crazy Eyes '' . Toronto Sun .
Retrieved October 23 , 2014 . Jump up ^ Leopold , Todd ( June 6 , 2014 ) . `` ' Orange is the New Black ' : Five things to expect from season 2 '' . CNN .
Retrieved September 6 , 2014 . Jump up ^ Hooton , Christopher ( June 4 , 2014 ) . `` Orange Is The New Black : Season 1 recap ahead of the new episodes '' . The
Independent . Retrieved September 6 , 2014 . Jump up ^ Schaefer , Megan ( June 3 , 2014 ) .
</item 14>

<item 15>
Crazy Eyes (character)
Deadline.com . Retrieved September 5 , 2014 . Jump up ^ Kohan , Jenji ( writer / creator ) ; Herrmann , Tara ( producer ) ; Burley , Mark ( producer ) ( May 13
, 2014 ) . Orange Is the New Black : Season 1 -- `` I Was n't Ready '' audio commentary ( Blu - ray ) . Lionsgate . Event occurs at 37 : 00 -- 37 : 30 . Jump up
^ `` Uzo Aduba '' . Internet Movie Database . Retrieved June 12 , 2015 . Jump up ^ `` Orange is the New Black Season 2 Episode 3 : Hugs Can Be Deceiving '' .
TV.com . Retrieved September 5 , 2014 . Jump up ^ Potts , Kimberly ( June 18 , 2014 ) . `` The 10 Best ' Orange Is the New Black ' Character Backstories '' .
Yahoo ! TV . Retrieved September 5 , 2014 . Jump up ^ White , Chelsea F.C. ( October 2 , 2013 ) . `` Spot the difference !
</item 15>

<item 16>
Crazy Eyes (character)
TV.com . Retrieved September 6 , 2014 . Jump up ^ Reed , Alex ( July 22 , 2014 ) . `` ' Orange Is the New Black ' Star Uzo Aduba on ' Crazy Eyes ' : ' People
Underestimate Her ' ( Video ) '' . The Wrap . Retrieved September 6 , 2014 . Jump up ^ Surette , Tim . `` Orange Is the New Black Season 2 Review , Part 2 (
Episodes 7 - 13 ) : Fight the Power '' . TV.com . Retrieved September 6 , 2014 . Jump up ^ Surette , Tim . `` Orange Is the New Black Season 2 Review , Part 1 (
Episodes 1 -- 6 ) : Conflict Over Community '' . TV.com . Retrieved September 6 , 2014 . Jump up ^
http://www.bustle.com/articles/90452-who-is-crazy-eyes-love-interest-on-orange-is-the-new-black-emily-althaus-character-has Jump up ^ Harnick , Chris ( June 18
, 2016 ) .
</item 16>

<item 17>
Crazy Eyes (character)
It is mentioned that she took a plea deal . When the inmates take advantage of a temporary lack of security and enjoy the nearby lake and woods , Kukudio
insists that she and Suzanne run away together . Suzanne refuses and their relationship becomes rocky . In `` People Persons , CO Humphrey commands the two of
them to fight . Suzanne rejects this but Maureen , who wants to fight , provokes her by launching into a stream of insults . Suzanne fully retaliates by
throwing Maureen to the ground and beating her repeatedly , until the Dominicans pull her off . This fight leads her to extreme guilt and a wish to punish
herself . She demonstrates this especially when a peaceful protest in the jail cafeteria turns into a chaotic scene and Poussey Washington dies by suffocation .
Whilst the inmates grieve over her death , Suzanne believes that Poussey is alive and tries numerous times to suffocate herself . Finally , she is sent to
Medical and is placed in a bed next to Kukudio . Season 5 ( edit ) In season five , Suzanne continues to recover from her injuries and also goes out of her way
to help Maureen , whose injuries are severe .
</item 17>

<item 18>
Crazy Eyes (character)
Eventually , she turns to new prison counsellor Berdie Rogers 's drama class . There , she begins writing a surrealistic science - fiction erotica series called
`` The Time Hump Chronicles '' which , although considered obscene and strange by both Rogers and Taystee , becomes an instant hit amongst the inmates .
Although they prove to be therapeutic for her mental health , Suzanne becomes stressed and irritated with the constant harassment by the other inmates for more
material , the persistent ideas that are being floated past her and the fan - fiction that is left at her bunk or lying around . Soon , some of the extracts
find their way into the hands of the COs , resulting in Officer Donaldson being mocked by both his colleagues and the inmates alike upon the realization that he
is the inspiration for one of the characters . This leads to Rogers ' suspension . Meanwhile , Suzanne is taken by surprise when she discovers that one of her
more prolific fans , Maureen Kukudio , is actually interested in her romantically . Suzanne seeks advice from Lorna about how to respond ; she admits she finds
Maureen attractive , but she has never had a girlfriend before and subsequently feels she must back away from a sexual liaison .
</item 18>

<item 19>
My Next Guest Needs No Introduction with David Letterman
2016 Degrassi : Next Class Fuller House Lego Friends : The Power of Friendship Flaked Lost & Found Music Studios The Ranch Kong : King of the Apes Marseille
Voltron : Legendary Defender Word Party World of Winx Stranger Things Home : Adventures with Tip & Oh Last Chance U Beat Bugs Ask the StoryBots Kulipari : An
Army of Frogs Easy Luke Cage Skylanders Academy The Crown 3 % Luna Petunia The OA Travelers Trollhunters Since 2017 One Day at a Time A Series of Unfortunate
Events Frontier Santa Clarita Diet Abstract : The Art of Design Ultimate Beastmaster Legend Quest Buddy Thunderstruck Iron Fist Julie 's Greenroom Ingobernable
13 Reasons Why Mystery Science Theater 3000 : The Return Bill Nye Saves the World Dear White People Cable Girls Spirit Riding Free Anne with an E El Chapo Free
Rein GLOW Castlevania Friends from College Ozark The Worst Witch Atypical True and the Rainbow Kingdom Greenhouse Academy The Confession Tapes American Vandal
Neo Yokio Jack Whitehall : Travels with My Father Big Mouth The Magic School Bus Rides Again Suburra Mindhunter Super Monsters Cuando conocí al Chapo :
</item 19>

<item 20>
Anne (TV series)
) Netflix original series Current Since 2013 House of Cards Orange Is the New Black Since 2014 BoJack Horseman Since 2015 Unbreakable Kimmy Schmidt Chef 's
Table Daredevil Grace and Frankie Residue Sense8 Club de Cuervos Project Mc Dinotrux Narcos Master of None Jessica Jones F Is for Family Making a Murderer Real
Rob Since 2016 Degrassi : Next Class Fuller House Lego Friends : The Power of Friendship Flaked Lost & Found Music Studios The Ranch Kong : King of the Apes
Marseille Voltron : Legendary Defender Word Party World of Winx Stranger Things Home : Adventures with Tip & Oh Last Chance U Beat Bugs Ask the StoryBots
Kulipari : An Army of Frogs Easy Luke Cage Skylanders Academy The Crown 3 % Luna Petunia The OA Travelers Trollhunters Since 2017 One Day at a Time A Series of
Unfortunate Events Frontier Santa Clarita Diet Abstract : The Art of Design Ultimate Beastmaster Legend Quest Buddy Thunderstruck Iron Fist Julie 's Greenroom
Ingobernable 13 Reasons Why Mystery Science Theater 3000 : The Return Bill Nye Saves the World Dear White People Cable Girls Spirit Riding Free Anne with an E
</item 20>
=== END ITEM id=d61f1e72131326c3 ===

=== ITEM id=f42c8d285361f2bc ===
Gold sentences and facts:
Sentence 0: The total number of languages natively spoken in Africa is variously estimated ( depending on the delineation of language vs. dialect ) at between 1,250 to 2,100 , and by some counts at `` over 3,000 '' , Nigeria alone has over 500 languages ( according to the count of SIL Ethnologue ) , one of the greatest concentrations of linguistic diversity in the world .
  Fact 0.0: The total number of languages natively spoken in Africa is variously estimated at between 1,250 and 2,100, depending on the delineation of language vs. dialect.
  Fact 0.1: Some counts put the number of languages natively spoken in Africa at 'over 3,000'.
  Fact 0.2: Nigeria alone has over 500 languages, according to the count of SIL Ethnologue.
  Fact 0.3: Nigeria is one of the greatest concentrations of linguistic diversity in the world.

Retrieved items:
<item 1>
Sub-Saharan Africa
Life ( Exp . ) ( Life Expectancy 2006 ) , Literacy ( Male / Female 2006 ) , Trans ( Transparency 2009 ) , HDI ( Human Development Index ) , EODBR ( Ease of
Doing Business Rank June 2008 through May 2009 ) , SAB ( Starting a Business June 2008 through May 2009 ) , PFI ( Press Freedom Index 2009 ) Languages and
ethnic groups ( edit ) Further information : Languages of Africa and List of African ethnic groups Map showing the traditional language families spoken in
Africa : Afroasiatic Austronesian Indo - European Khoisan Niger - Congo Nilo - Saharan A San man ( Khoisan ) An Afrikaner family ( Indo - European ) Saho women
( Afroasiatic ) Maasai women and children ( Nilo - Saharan ) Yoruba drummers ( Niger - Congo ) Sub-Saharan Africa contains over 1,000 languages , which is
around 1 / 6 of the world 's total .
</item 1>

<item 2>
Languages of Africa
Jump up ^ `` English '' . Jump up ^ `` French '' . Ethnologue.com . Retrieved 2017 - 07 - 11 . Jump up ^ William Edmiston ; Annie Dumenil ( 2015 - 01 - 01 ) .
La France contemporaine . Cengage Learning . p. 90 . ISBN 978 - 1 - 305 - 80441 - 8 . Jump up ^ `` Gikuyu '' . Jump up ^ Ethnologue ( 2009 ) cites 18 , 5
million L1 and 15 million L2 speakers in Nigeria in 1991 ; 5.5 million L1 speakers and half that many L2 speakers in Niger in 2006 , 0.8 million in Benin in
2006 , and just over 1 million in other countries . Jump up ^ `` Ibo - Language Information & Resources '' . Jump up ^ `` Kongo '' . Jump up ^ `` Luganda '' .
Jump up ^ `` Dholuo '' . Jump up ^ `` Malagasy '' . Jump up ^ `` Morisyen '' .
</item 2>

<item 3>
Languages of Africa
English , French and Portuguese are important languages in Africa . About 130 million , 115 million and 30 million Africans , respectively , speak them as
either native or secondary languages . Portuguese has become the national language of Angola . Through ( among other factors ) sheer demographic weight ,
Africans are increasingly taking ownership of these three world languages and having an ever greater influence on their development and growth . Linguistic
features ( edit ) Some linguistic features are particularly common among languages spoken in Africa , whereas others are less common . Such shared traits
probably are not due to a common origin of all African languages . Instead , some may be due to language contact ( resulting in borrowing ) and specific idioms
and phrases may be due to a similar cultural background . Phonological ( edit ) Some widespread phonetic features include : certain types of consonants , such
as implosives ( / ɓa / ) , ejectives ( / kʼa / ) , the labiodental flap and in southern Africa , clicks ( / ǂa / , / ŋǃa / ) . True implosives are rare outside
Africa , and clicks and the flap almost unheard of .
</item 3>

<item 4>
Languages of Africa
Despite this , German is still spoken in Namibia , mostly among the white population . Although it lost its official status in the 1990s , it has been
redesignated as a national language . Indian languages such as Gujarati are spoken by South Asian expatriates exclusively . In earlier historical times , other
Indo - European languages could be found in various parts of the continent , such as Old Persian and Greek in Egypt , Latin and Vandalic in North Africa and
Modern Persian in the Horn of Africa . Small families ( edit ) The three small Khoisan families of southern Africa have not been shown to be closely related to
any other major language family . In addition , there are various other families that have not been demonstrated to belong to one of these families . ( The
questionable branches of Nilo - Saharan were covered above , and are not repeated here . ) Mande , some 70 languages , including the major languages of Mali and
Guinea . These are generally thought to be divergent Niger -- Congo , but debate persists .
</item 4>

<item 5>
Languages of Africa
Although many mid-sized languages are used on the radio , in newspapers and in primary - school education , and some of the larger ones are considered national
languages , only a few are official at the national level . The African Union declared 2006 the `` Year of African Languages '' . Contents ( hide ) 1 Language
groups 1.1 Afroasiatic languages 1.2 Nilo - Saharan languages 1.3 Niger -- Congo languages 1.4 Other language families 1.4. 1 Austronesian 1.4. 2 Indo -
European 1.4. 3 Small families 1.4. 4 Creole languages 1.4. 5 Unclassified languages 1.4.
</item 5>

<item 6>
Languages of Africa
Trade languages are another age - old phenomenon in the African linguistic landscape . Cultural and linguistic innovations spread along trade routes and
languages of peoples dominant in trade developed into languages of wider communication ( lingua franca ) . Of particular importance in this respect are Berber (
North and West Africa ) , Jula ( western West Africa ) , Fulfulde ( West Africa ) , Hausa ( West Africa ) , Lingala ( Congo ) , Swahili ( Southeast Africa ) ,
Somali ( Horn of Africa ) and Arabic ( North Africa and Horn of Africa ) . After gaining independence , many African countries , in the search for national
unity , selected one language , generally the former colonial language , to be used in government and education . However , in recent years , African countries
have become increasingly supportive of maintaining linguistic diversity . Language policies that are being developed nowadays are mostly aimed at
multilingualism . Official languages ( edit ) Official languages in Africa : Afrikaans Portuguese Arabic Spanish English Swahili French other languages Besides
the former colonial languages of English , French , Portuguese and Spanish , the following languages are official at the national level in Africa (
non-exhaustive list ) : Afroasiatic Arabic in Comoros , Chad ,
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
Several of these are extinct , and adequate comparative data is thus unlikely to be forthcoming . Hombert & Philippson ( 2009 ) list a number of African
languages that have been classified as language isolates at one point or another . Many of these are simply unclassified , but Hombert & Philippson believe
Africa has about twenty language families , including isolates . Beside the possibilities listed above , there are : Aasax or Aramanik ( Tanzania ) ( South
Cushitic ? contains non-Cushitic lexicon ) Imeraguen ( Mauritania ) - Hassaniyya Arabic restructured on an Azêr ( Soninke ) base Kara ( Fer ? ) ( Central
African Republic ) Oblo ( Cameroon ) ( Adamawa ? Extinct ? ) Roger Blench notes a couple additional possibilities : Defaka ( Nigeria ) Dompo ( Ghana ) Sign
languages ( edit ) See also : List of sign languages § Africa Many African countries have national sign languages , such as Algerian Sign Language , Tunisian
Sign Language , Ethiopian Sign Language . Other sign languages are restricted to small areas or single villages , such as Adamorobe Sign Language in Ghana .
</item 8>

<item 9>
Languages of Africa
Some neighbouring Bantu languages ( notably Xhosa and Zulu ) have clicks as well , but these were adopted from Khoisan languages . The Khoisan languages are
also tonal . Creole languages ( edit ) Due partly to its multilingualism and its colonial past , a substantial proportion of the world 's creole languages are
to be found in Africa . Some are based on Indo - European languages ( e.g. Krio from English in Sierra Leone and the very similar Pidgin in Nigeria and parts of
Cameroon ; Cape Verdean Creole in Cape Verde and Guinea - Bissau Creole in Guinea - Bissau and Senegal , both from Portuguese ; Seychellois Creole in the
Seychelles and Mauritian Creole in Mauritius , both from French ) ; some are based on Arabic ( e.g. Juba Arabic in the southern Sudan , or Nubi in parts of
Uganda and Kenya ) ; some are based on local languages ( e.g. Sango , the main language of the Central African Republic ) ; while in Cameroon a creole based on
French , English and local African languages known as Camfranglais has started to become popular .
</item 9>

<item 10>
Languages of Africa
Chad , Djibouti , Egypt , Eritrea , Mauritania , Somalia , Sudan , Tunisia , Algeria , Libya and Morocco Berber in Morocco and Algeria Amharic in Ethiopia
Somali in Somalia Tigrinya in Eritrea Austronesian Malagasy in Madagascar Indo - European Afrikaans Niger - Congo Chewa in Malawi and Zimbabwe Comorian in the
Comoros Kinyarwanda in Rwanda Kirundi in Burundi Sesotho in Lesotho , South Africa and Zimbabwe Setswana / Tswana in Botswana and South Africa Shona , Sindebele
in Zimbabwe Sepedi in South Africa Ndebele in South Africa Swahili in Tanzania , Kenya , Rwanda and Uganda Swati in Swaziland and South Africa Tsonga in South
Africa Venda in South Africa Xhosa in South Africa Zulu in South Africa Creoles Mauritian Creole in Mauritius Sango in the Central African Republic Seychellois
Creole in the Seychelles Cross-border languages ( edit ) The colonial borders established by European powers following the Berlin Conference in 1884 -- 1885
divided a great many ethnic groups and African language speaking communities .
</item 10>

<item 11>
Languages of Africa
( 1998 ) . The Language of African Literature . Africa World Press . p. ix . ISBN 0 - 86543 - 534 - 0 . Retrieved 2011 - 06 - 23 . Africa is incredibly rich in
language -- over 3,000 indigenous languages by some counts , and many creoles , pidgins , and lingua francas . Jump up ^ `` Ethnologue report for Nigeria '' .
Ethnologue Languages of the World . Jump up ^ `` HUMAN DEVELOPMENT REPORT 2004 '' ( PDF ) . United Nations Development Programme. 2004 . Jump up ^ African Union
Summit 2006 Khartoum , Sudan . SARPN . Jump up ^ Language , Volume 61 , Issues 3 - 4 . Linguistic Society of America . 1985 . p. 695 . Retrieved 31 January 2017
. Jump up ^ Blench , Roger ( 2006 ) . Archaeology , Language , and the African Past . Rowman Altamira . p. 108 . ISBN 0759104662 .
</item 11>

<item 12>
Languages of Africa
There are several other small families and language isolates , as well as languages that have yet to be classified . In addition , Africa has a wide variety of
sign languages , many of which are language isolates ( see below ) . The total number of languages natively spoken in Africa is variously estimated ( depending
on the delineation of language vs. dialect ) at between 1,250 to 2,100 , and by some counts at `` over 3,000 '' , Nigeria alone has over 500 languages (
according to the count of SIL Ethnologue ) , one of the greatest concentrations of linguistic diversity in the world . Around a hundred languages are widely
used for inter-ethnic communication . Arabic , Somali , Berber , Amharic , Oromo , Igbo , Swahili , Hausa , Manding , Fulani and Yoruba are spoken by tens of
millions of people . Twelve dialect clusters ( which may group up to a hundred linguistic varieties ) are spoken by 75 percent , and fifteen by 85 percent , of
Africans as a first or additional language .
</item 12>

<item 13>
Languages of Africa
In addition , the languages of Africa languages include several unclassified languages and sign languages . The earliest Afroasiatic languages are associated
with the Capsian culture , the Nilo - Saharan languages are linked with the Khartoum Mesolithic / Neolithic , the Niger - Congo languages are correlated with
the west and central African hoe - based farming traditions and the Khoisan languages are matched with the south and southeastern Wilton industries . More
broadly , the Afroasiatic family is tentatively grouped within the Nostratic superfamily , and the Nilo - Saharan and Niger - Congo phyla form the Niger -
Saharan macrophylum . Afroasiatic languages ( edit ) Main article : Afroasiatic languages Afroasiatic languages are spoken throughout North Africa , the Horn of
Africa , West Asia and parts of the Sahel . There are approximately 375 Afroasiatic languages spoken by over 350 million people . The main subfamilies of
Afroasiatic are the Berber languages , Semitic languages , Chadic languages and the Cushitic languages . The Afroasiatic Urheimat is uncertain .
</item 13>

<item 14>
Languages of Africa
Languages of Africa - wikipedia Languages of Africa Jump to : navigation , search The traditional language families spoken in Africa : Afroasiatic Nilo -
Saharan Niger -- Congo Bantu Khoisan Indo - European Austronesian The languages of Africa are divided into six major language families : Afroasiatic languages
are spread throughout Western Asia , North Africa , the Horn of Africa and parts of the Sahel . Austronesian languages are spoken in Madagascar . Indo -
European languages are spoken in South Africa and Namibia ( Afrikaans , English , German ) and are used as lingua francas in the former colonies of Britain (
English ) , former colonies of France ( French ) , former colonies of Portugal ( Portuguese ) , former colonies of Spain ( Spanish ) and the current Spanish
territories of Ceuta , Melilla and the Canary Islands ( Spanish ) . Khoe languages are concentrated in the Kalahari Desert of Namibia and Botswana . Niger --
Congo languages ( Bantu and non-Bantu ) cover West , Central , Southeast and Southern Africa . Nilo - Saharan languages ( unity debated ) are spoken from
Tanzania to Sudan and from Chad to Mali .
</item 14>

<item 15>
Languages of Africa
These are generally thought to be divergent Niger -- Congo , but debate persists . Ubangian , some 70 languages , centered on the languages of the Central
African Republic ; may be Niger -- Congo Khoe , around 10 languages , the primary family of Khoisan languages of Namibia and Botswana Sandawe , an isolate of
Tanzania , possibly related to Khoe Kx'a , a language of Southern Africa Tuu , or Taa - ǃKwi , two surviving languages Hadza , an isolate of Tanzania Bangime ,
a likely isolate of Mali Jalaa , a likely isolate of Nigeria Laal , a possible isolate of Chad Khoisan is a term of convenience covering some 30 languages
spoken by around 300,000 -- 400,000 people . There are five Khoisan families that have not been shown to be related to each other : Khoe , Tuu and Kx'a , which
are found mainly in Namibia and Botswana , as well as Sandawe and Hadza of Tanzania , which are language isolates . A striking feature of Khoisan languages ,
and the reason they are often grouped together , is their use of click consonants .
</item 15>

<item 16>
Languages of Africa
000,000 Eritrea Tshiluba Niger -- Congo 6,300,000 ( 1991 ) national language of Democratic Republic of the Congo Tswana Niger -- Congo 5,800,000 South Africa ,
Botswana Umbundu Niger -- Congo 6,000,000 recognised national language of Angola Xhosa Niger -- Congo 7,600,000 South Africa , Zimbabwe Yoruba Niger -- Congo
28,000,000 Zulu Niger -- Congo 10,400,000 South Africa See also ( edit ) Africa portal Language portal General ( edit ) Languages of the African Union Writing
systems of Africa Journal of West African Languages Works ( edit ) Polyglotta Africana The Languages of Africa Classifiers ( edit ) Karl Lepsius Wilhelm Bleek
Carl Meinhof Diedrich Westermann Joseph Greenberg Notes ( edit ) Jump up ^ Heine , Bernd ; Heine , Bernd , eds. ( 2000 ) . African Languages : an Introduction .
Cambridge University Press . Jump up ^ Epstein , Edmund L. ; Kole , Robert , eds. ( 1998 ) . The Language of African Literature . Africa World Press .
</item 16>

<item 17>
Languages of Africa
5 Unclassified languages 1.4. 6 Sign languages 2 Language in Africa 2.1 Official Languages 2.2 Cross-border languages 2.3 Language change and planning 2.4
Demographics 3 Linguistic features 3.1 Phonological 3.2 Syntactic 3.3 Semantic 4 Number of speakers 5 See also 5.1 General 5.2 Works 5.3 Classifiers 6 Notes 7
References 8 External links Language groups ( edit ) Clickable map showing the traditional language families , subfamilies and major languages spoken in Africa
Most languages spoken in Africa belong to one of three large language families : Afroasiatic , Nilo - Saharan and Niger -- Congo . Another hundred belong to
small families such as Ubangian ( sometimes grouped within Niger - Congo ) and the various families called Khoisan , or the Indo - European and Austronesian
language families mainly spoken outside Africa ; the presence of the latter two dates to 2,600 and 1,500 years ago , respectively . In addition , the languages
of Africa languages include several unclassified languages and sign languages .
</item 17>

<item 18>
Languages of Africa
In addition to the ( likely modest ) impact of borders , there are also cases of dialect levelling ( such as in Igbo and probably many others ) , koinés ( such
as N'Ko and possibly Runyakitara ) and emergence of new dialects ( such as Sheng ) . In some countries , there are official efforts to develop standardized
language versions . There are also many less widely spoken languages that may be considered endangered languages . Demographics ( edit ) Further information :
Demographics of Africa Of the 1 billion Africans ( in 2009 ) , about 17 percent speak an Arabic dialect . About 10 percent speak Swahili , the lingua franca of
Southeast Africa ; about 5 percent speak a Berber dialect ; and about 5 percent speak Hausa , which serves as a lingua franca in much of the Sahel . Other
important West African languages are Yoruba , Igbo and Fula . Major Horn of Africa languages are Amharic , Oromo and Somali . Important South African languages
are Zulu , Xhosa and Afrikaans . English , French and Portuguese are important languages in Africa .
</item 18>

<item 19>
Languages of Africa
700,000 Malawi , Zimbabwe English Indo - European 6,500,000 ( estimated ) see List of territorial entities where English is an official language French Indo -
European 700,330 ( estimated ) see List of territorial entities where French is an official language Fulani Niger -- Congo 25,000,000 Gikuyu Niger -- Congo
6,600,000 Hausa Afroasiatic 34,000,000 Nigeria , Niger Igbo Niger -- Congo 18,000,000 Kinyarwanda Niger -- Congo 9,800,000 Rwanda Kirundi Niger -- Congo
8,800,000 Burundi Kongo Niger -- Congo 5,600,000 recognised national language of Angola Lingala Niger -- Congo 5,500,000 national language of Democratic
Republic of the Congo Luganda Niger - Congo 4,130,000 native language of Uganda Luo Nilo - Saharan ( probable ) 4,200,000 Malagasy Austronesian 18,000,000
Madagascar Mauritian Creole Indo - European 1,135,000 native language of Mauritius Mossi Niger -- Congo 7,600,
</item 19>

<item 20>
Languages of Africa
Case , tense and other categories may be distinguished only by tone . Semantic ( edit ) Quite often , only one term is used for both animal and meat ; the word
nama or nyama for animal / meat is particularly widespread in otherwise widely divergent African languages . Number of speakers ( edit ) The following is a
table displaying the number of speakers of given languages within Africa : Language Family Native speakers ( L1 ) Official status per country Afrikaans Indo -
European 7,200,000 South Africa Akan Niger -- Congo 11,000,000 None . Government sponsored language of Ghana Amharic Afroasiatic 21,800,000 Ethiopia Arabic
Afroasiatic 150,000,000 but with separate mutually unintelligible varieties Algeria , Chad , Comoros , Djibouti , Egypt , Eritrea , Libya , Mauritania , Morocco
, Somalia , Sudan , Tunisia Berber Afroasiatic 56,000,000 ( estimated ) ( including separate unintelligible varieties ) Morocco , Algeria Chewa Niger -- Congo
9,700,000 Malawi , Zimbabwe English Indo - European 6,500,
</item 20>
=== END ITEM id=f42c8d285361f2bc ===
