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

=== ITEM id=06d72ad582fbfe2e ===
Gold sentences and facts:
Sentence 0: On the November 19 , 1999 , episode of Millionaire , Carpenter proceeded to advance to the million - dollar question without using any lifelines . He then used his Phone - A-Friend to call his father not for help , but rather to tell him he was going to win the game . Carpenter answered the question correctly and became the show 's first millionaire . His win gave him national recognition and led to multiple talk show appearances , as well as reappearances on Millionaire itself .
  Fact 0.0: On the November 19, 1999 episode of Millionaire, Carpenter advanced to the million-dollar question.
  Fact 0.1: Carpenter advanced to the million-dollar question without using any lifelines.
  Fact 0.2: Carpenter used Phone-A-Friend to call his father.
  Fact 0.3: Carpenter did not call his father for help with the question.
  Fact 0.4: Carpenter called his father to tell him he was going to win the game.
  Fact 0.5: Carpenter answered the million-dollar question correctly.
  Fact 0.6: Carpenter became the show's first millionaire.
  Fact 0.7: Carpenter's win gave him national recognition.
  Fact 0.8: Carpenter's win led to multiple talk show appearances.
  Fact 0.9: Carpenter's win led to reappearances on Millionaire itself.

Retrieved items:
<item 1>
John Carpenter (game show contestant)
Carpenter answered the question correctly and became the show 's first millionaire . His win gave him national recognition and led to multiple talk show
appearances , as well as reappearances on Millionaire itself . Contents ( hide ) 1 Career and family 2 Who Wants to Be a Millionaire 3 Later work 3.1 Other game
show appearances 4 See also 5 References 6 External links Career and family ( edit ) Carpenter is from Northampton , Massachusetts . His father , Tom , worked
as a computer program analyst for the Department of Veterans Affairs , while his mother , Gail , served as an administrative assistant for the Massachusetts
Audubon Society . In 1986 , he enrolled at Rutgers University and graduated in 1990 with a degree in economics . In January 1991 , he joined the Internal
Revenue Service after completing government exams and tests . In November 1996 , Carpenter met his future wife , Deborah , who was studying for a master 's
degree at Southern Connecticut State University and worked as a manager of a Fleet Bank branch in New Haven . They married in August 1998 .
</item 1>

<item 2>
Catch Me If You Can
Christopher Walken as Frank Abagnale , Sr. , Frank 's father , and a World War II veteran . Frank , Sr. loses his wife Paula and most of his wealth after he
committed tax evasion . Frank , Sr. dies after falling down a staircase in a train station . Nathalie Baye as Paula Abagnale . Frank , Sr. meets her when she is
18 years old in Montrichard , France during World War II . Five weeks later , the couple marries . They divorce when Frank Jr. is 16 , leaving Paula to marry
Jack Barnes , with whom she has a daughter . Amy Adams as Brenda Strong . Before becoming a nurse , Brenda had an abortion . Her strict Lutheran parents disown
her , until they meet Frank , Jr . Martin Sheen as Roger Strong , Brenda 's father , and Carol 's husband . Roger is a well - recognized district attorney in
Louisiana and is not easily convinced that Frank , Jr. graduated from law school . James Brolin as Jack Barnes , an associate of Frank , Sr.
</item 2>

<item 3>
John Carpenter (game show contestant)
The show within the show is hosted by Gordon Elliott , with Eartha Kitt and Didi Conn appearing as celebrity participants . With Rod L. Evans , Carpenter
co-authored a trivia book titled Matching Wits With the Million - Dollar Mind : The World 's Hardest Trivia Quizzes From America 's First Quiz Show Millionaire
. The book was published by Berkley Books in 2002 . Other game show appearances ( edit ) In 2000 , Carpenter appeared in the Who Wants to Be a Millionaire
Champions Edition , in which previous contestants who won $250,000 -- $1,000,000 played again , with half of their additional winnings from the Champions
Edition going to a charity of their choice . Carpenter won $250,000 , bringing his total Millionaire winnings to $1,250,000 . In 2004 , Carpenter participated
in Super Millionaire , as one of the `` Three Wise Men '' on the episode during which Robert `` Bob - O '' Essig won $1,000,000 . He later participated as part
of the Mob on NBC 's 1 vs.
</item 3>

<item 4>
John Carpenter (game show contestant)
, 15 Years After It Premiered '' . Huffington Post . Archived from the original on August 22 , 2015 . Retrieved July 9 , 2015 . Jump up ^ de Moraes , Lisa (
November 23 , 1999 ) . `` Drab ' Millionaire ' Winner Emerges as a Media Animal '' . The Washington Post . p . C07 . Jump up ^ Moore , Frazier ( January 6 ,
2001 ) . `` Wizard of ' Oz ' lives with permanent reminder of gritty show '' . The San Diego Union Tribune . p . E6 . Jump up ^ `` Matching Wits with the
Million - Dollar Mind : The World ; s Hardest Trivia Quizzes from America 's First Quiz Show Millionaire '' . The Book Depository . Archived from the original
on October 25 , 2015 . Retrieved October 24 , 2015 . Jump up ^ Deggans , Eric ( May 12 , 2000 ) . `` Miami ' Millionaire ' gets 2nd shot at final answer '' .
St.
</item 4>

<item 5>
Catch Me If You Can
On the following Monday , Carl is nervous that Frank has not yet arrived at work . However , Frank eventually arrives and they discuss their next case . The
ending credits reveal that Frank has been happily married for 26 years , has three sons , lives in the Midwest , is still good friends with Carl , has caught
some of the world 's most elusive money forgers , and earns millions of dollars each year because of his work creating unforgeable checks . Cast ( edit )
Leonardo DiCaprio and the real Frank Abagnale . Leonardo DiCaprio as Frank Abagnale , Jr . Before his 19th birthday , Frank successfully conned millions of
dollars ' worth of checks as a Pan Am pilot , doctor , and Louisiana parish prosecutor . Tom Hanks as Carl Hanratty , an FBI agent who pursues Frank for most of
the film . Hanratty is often teased by other agents who take check fraud as a joke . Hanratty is divorced , and his daughter and ex-wife live in Chicago . In
the end , Carl and Frank become great friends . Christopher Walken as Frank Abagnale , Sr.
</item 5>

<item 6>
John Carpenter (game show contestant)
The $1 million question was , `` Which of these U.S. Presidents appeared on the television series ' Laugh - In ' ? '' , with the choices being A ) Lyndon
Johnson , B) Richard Nixon , C ) Jimmy Carter , and D ) Gerald Ford . Carpenter used his Phone - A-Friend lifeline to call his father not for help , but rather
to inform him that he knew the answer . Carpenter later explained , `` I thought I 'd look so cocky if I did n't use any lifelines , so I faked it . '' With his
win , Carpenter became the first contestant in the worldwide Millionaire franchise to win the show 's top prize . He said that the only question that had
flustered him was one which asked for the location of the Gunfight at the O.K. Corral . Carpenter eventually remembered that the film Tombstone included the
gunfight , and he replied correctly with the answer ' Tombstone , Arizona ' . While taking a vacation after his win , Carpenter considered quitting his job with
the IRS , but eventually decided against it .
</item 6>

<item 7>
Santa Claus
Monopoly Bruce Wayne Tony Stark Prince Abakaliki of Nigeria Thurston Howell III Willy Wonka Lucius Malfoy Tony Montana Lara Croft Mario 2007 Scrooge McDuck Ming
the Merciless Richie Rich Mom Jed Clampett C. Montgomery Burns Carter Pewterschmidt Bruce Wayne Thurston Howell III Tony Stark Fake Steve Jobs Gomez Addams
Willy Wonka Lucius Malfoy Princess Peach 2008 Uncle Sam Scrooge McDuck Richie Rich Gordon Gekko Jabba the Hutt Ebenezer Scrooge Tony Stark Thurston Howell III
Bruce Wayne Adrian Veidt Jed Clampett Artemis Fowl II C. Montgomery Burns Lara Croft Mr. Monopoly Carlisle Cullen Scrooge McDuck Richie Rich Tony Stark Jed
Clampett Adrian Veidt Bruce Wayne Tooth fairy Thurston Howell III Sir Topham Hatt Artemis Fowl II C. Montgomery Burns Chuck Bass Jay Gatsby Lucille Bluth 2011
Scrooge McDuck Carlisle Cullen Artemis Fowl II Richie Rich Jed Clampett Tony Stark Smaug Bruce Wayne Mr.
</item 7>

<item 8>
Catch Me If You Can
Soon , Frank 's cons increase and he even impersonates an airline pilot . He forges Pan Am payroll checks and succeeds in stealing over $2.8 million . Meanwhile
, Carl Hanratty , an FBI bank fraud agent , begins tracking Frank . Carl and Frank meet at a hotel , where Frank convinces Carl his name is Barry Allen of the
Secret Service , and that he was also after the fraud . Frank leaves , Carl angrily realizing a minute too late that he has been fooled . Later , at Christmas ,
Carl is still at work when Frank calls him , attempting to apologize for duping Carl . Carl rejects his apology and tells him he will soon be caught , but
laughs when he realizes Frank actually called him because he has no one else to talk to . Frank hangs up , and Carl continues to investigate , suddenly
realizing ( thanks to a waiter ) that the name `` Barry Allen '' is from the Flash comic books and that Frank is actually a teenager . Frank , meanwhile , has
expanded his con to include the identities of a doctor and lawyer . While playing Dr. Frank Conners , he falls in love with Brenda .
</item 8>

<item 9>
John Carpenter (game show contestant)
Retrieved September 6 , 2009 . ^ Jump up to : `` Who Wants to Be a Millionaire '' . Gameshow Hall of Fame . GSN . January 21 , 2007 . ^ Jump up to : Vigoda ,
Arlene ( November 22 , 1999 ) . `` Million - dollar winner untaxed by celebrity '' . USA Today . Gannett Company . p. 1D . Jump up ^ `` Taxman scoops a million
'' . BBC News . November 21 , 1999 . Archived from the original on June 21 , 2015 . Retrieved August 1 , 2014 . Jump up ^ Davis , Kristin ( November 2000 ) . ``
I 'm Rich ! ( Now what ? ) '' . Kiplinger 's Personal Finance . pp. 93 -- 94 . ^ Jump up to : Duca , Lauren ( August 15 , 2014 ) . `` The Final Answer On Who
Wants To Be A Millionaire ? , 15 Years After It Premiered '' .
</item 9>

<item 10>
John Carpenter (game show contestant)
He explained to Kiplinger 's Personal Finance that `` after the taxes , it 's not change - your - life kind of money if you want to eat every day . '' Carpenter
also described the fame as having a bigger impact on his life than the money , later stating : `` The money does n't change your life . What happens afterwards
might . '' Later work ( edit ) Shortly after winning on Millionaire , Carpenter played himself in a Saturday Night Live skit . Donald Trump , played by Darrell
Hammond , announced that Carpenter would be his running - mate in the presidential election . Afterward , Carpenter pretended to call his father , then shouted
, `` Live from New York , it 's Saturday Night ! '' Carpenter also appeared on Good Morning America , Oprah Winfrey Show , Live with Regis and Kathie Lee , and
Late Show with David Letterman . Carpenter appeared as himself in the second half of the fourth season of Oz . He plays a contestant in a fictional TV game show
called Up Your Ante that the prisoners in Em City are watching .
</item 10>

<item 11>
John Carpenter (game show contestant)
John Carpenter ( game show contestant ) - wikipedia John Carpenter ( game show contestant ) Jump to : navigation , search John Carpenter 1968 ( age 48 -- 49 )
Education Rutgers University Occupation IRS agent Known for First top prize winner on Who Wants to Be a Millionaire Home town Northampton , Massachusetts John
Carpenter ( born c. 1968 ) is an American game show contestant and IRS agent . He is best known for becoming the first top prize winner on the United States
version of Who Wants to Be a Millionaire . He held the record for the largest single win in United States game show history , until it was broken by Rahim
Oberholtzer who won $1.12 million on another U.S. quiz show , Twenty One . Carpenter was also the first top prize winner among all international versions of the
Who Wants to Be a Millionaire ? series . On the November 19 , 1999 , episode of Millionaire , Carpenter proceeded to advance to the million - dollar question
without using any lifelines . He then used his Phone - A-Friend to call his father not for help , but rather to tell him he was going to win the game .
</item 11>

<item 12>
John Carpenter (game show contestant)
They married in August 1998 . At the time of his appearance on Millionaire , he was 31 years old . When he revealed his profession as an IRS officer on
Millionaire , Carpenter was playfully booed by the audience . Who Wants to Be a Millionaire ( edit ) $1 million ( 15 of 15 ) - no time limit Which of these U.S.
Presidents appeared on the television series `` Laugh - In '' ? A : Lyndon Johnson B : Richard Nixon C : Jimmy Carter D: Gerald Ford Carpenter was originally
uninterested in Millionaire but eventually tuned in one night after dinner while having friends over at his house . When he found the show 's higher - tier
questions to not be , in his words , `` any more difficult '' than the lower - tier ones , he decided to call in to the show 's hotline for a chance to become a
contestant . Carpenter answered all of the hotline questions correctly and was on the show within two days . Host Regis Philbin described Carpenter as having ``
cruised right through those first fourteen questions , '' he had proceeded to reach the final question without using any of his lifelines .
</item 12>

<item 13>
John Carpenter (game show contestant)
`` Miami ' Millionaire ' gets 2nd shot at final answer '' . St. Petersburg Times . Archived from the original on April 5 , 2008 . Retrieved October 9 , 2014 .
Jump up ^ Bracht , Mel ( May 26 , 2000 ) . `` Money is n't the root of happiness : Tulsan has more fun in 2nd Millionaire gig '' . NewsOK . Oklahoma Publishing
Company . Archived from the original on March 13 , 2017 . Retrieved October 9 , 2014 . Jump up ^ Super Millionaire . Season 1 . Episode 2 . February 23 , 2004 .
ABC . Jump up ^ 1 vs. 100 . Season 1 . Episode 3 . October 27 , 2006 . NBC . Jump up ^ Owen , Rob ( August 2 , 2007 ) . `` Dennis Miller rallies around game
show all - stars '' . Pittsburgh Post-Gazette . p . WE - 33 .
</item 13>

<item 14>
John Carpenter (game show contestant)
Pittsburgh Post-Gazette . p . WE - 33 . Jump up ^ Grosvenor , Carrie ( July 27 , 2009 ) . `` Millionaire Experts , Former Contestants Announced '' . About.com .
About Entertainment . Archived from the original on August 2 , 2009 . Retrieved May 2 , 2014 . Jump up ^ Who Wants to Be a Millionaire : 10th Anniversary
Celebration . Episode 6 . August 16 , 2009 . ABC . Jump up ^ Who Wants to Be a Millionaire . Season 8 . Episode 1 . September 7 , 2009 . Syndicated . External
links ( edit ) John Carpenter on IMDb Honorary titles Preceded by First Millionaire Top prize winner on Who Wants to Be a Millionaire ( U.S. )
</item 14>

<item 15>
Catch Me If You Can
Frank assumes he is lying at first , but Carl promises Frank he would never lie to him , and Carl takes him outside , where the French police escort him to
prison . The scene then flashes forward to a plane returning Frank home from prison , where Carl informs him that his father has died . Grief - stricken , Frank
escapes from the plane and goes back to his old house , where he finds his mother with the man she left his father for , as well as a girl who Frank realizes is
his half - sister . Frank gives himself up and is sentenced to 12 years in prison , getting visits from time to time from Carl . When Frank points out how one
of the checks Carl is carrying as evidence is fake , Carl convinces the FBI to offer Frank a deal by which he can live out the remainder of his sentence working
for the bank fraud department of the FBI , which Frank accepts . While working at the FBI , Frank misses the thrill of the chase and even attempts to fly as an
airline pilot again . He is cornered by Carl , who insists that Frank will return to the FBI job since no one is chasing him .
</item 15>

<item 16>
Catch Me If You Can
While playing Dr. Frank Conners , he falls in love with Brenda . While asking her father 's permission to marry her , he admits the truth about himself and asks
for help with the Louisiana State Bar exam . Carl tracks him to his engagement party and Frank is able to sneak out a bedroom window minutes before Carl bursts
in . Before leaving , Frank makes Brenda promise to meet him in Miami two days later so they can elope . Frank sees her waiting for him two days later , but
also notices plainclothes agents waiting to arrest him ; realizing he has been set up , he escapes on a flight to Europe . Seven months later , Carl shows his
boss that Frank has been forging checks all over western Europe and asks permission to go to Europe to look for him . When his boss refuses , Carl brings Frank
's checks to printing professionals who claim that the checks were printed in France . From an interview with Frank 's mother , Carl remembers that she was
actually born in Montrichard , France . He goes there and locates Frank , and tells him that the French police will kill him if he does not go with Carl quietly
.
</item 16>

<item 17>
Catch Me If You Can
However , Abagnale praised the idea . `` Even though I did n't see my dad again , every night after living a brilliant day and meeting many women , and making
much money , I 'd come back alone to a hotel room and I would just think of my mom and dad and fantasize about getting them back together again , and cry . It
's the justification of a fantasy . '' In the shooting script the character was referred to as Joseph Shea , but was changed to Carl Hanratty for unknown
reasons . Themes ( edit ) Catch Me if You Can deals with themes of broken homes and troubled childhoods . Spielberg 's parents divorced when he was a teenager ,
similar to Frank Abagnale 's situation . In the film , Carl Hanratty is also divorced from his wife , who lives with their daughter in Chicago . `` Some of my
films have had to do with broken homes and people on the run from their sad pasts '' , Spielberg stated . `` But there are those strands that got me to say :
you know , there 's something also about me that I can say through the telling of this kind of lighthearted story '' .
</item 17>

<item 18>
John Carpenter (game show contestant)
He later participated as part of the Mob on NBC 's 1 vs. 100 on October 27 , 2006 , and as a contestant on the Game Show Network game show Grand Slam .
Carpenter appeared on the August 16 , 2009 episode of Millionaire in prime time for its tenth anniversary . In the audience with him were his father , his wife
, and his son . Additionally , he was also the first expert in the `` Ask the Expert '' lifeline for the eighth season of the syndicated series . See also (
edit ) Biography portal List of Who Wants to Be a Millionaire ? top prize winners References ( edit ) Jump up ^ `` Millionaire Makeovers ! '' . People . Vol. 54
no . 20 . Time Inc . November 13 , 2000 . Archived from the original on September 11 , 2015 . Retrieved July 8 , 2015 . Jump up ^ Petrozello , Donna ( February
3 , 2000 ) . `` Million - plu $ reply an educated guess '' . New York Daily News . p. 101 .
</item 18>

<item 19>
John Carpenter (game show contestant)
New York Daily News . p. 101 . ^ Jump up to : Jerome , Jim ( December 6 , 1999 ) . `` Many Happy Returns '' . People . Vol. 52 no . 22 . Time Inc . Archived
from the original on September 30 , 2015 . Retrieved July 7 , 2015 . ^ Jump up to : Rosenthal , Phil ( November 20 , 1999 ) . `` Contestant wins $1 million '' .
Chicago Sun Times . p. 30 . Jump up ^ Taylor , Frances Grandy ( November 20 , 1999 ) . `` Final answer ? Quiz show : a million to 1 taxman '' . Hartford Courant
. p . A1 . Jump up ^ Bianculli , David ( November 22 , 1999 ) . `` Cool million makes red - hot TV '' . New York Daily News . Archived from the original on
September 11 , 2009 . Retrieved September 6 , 2009 .
</item 19>

<item 20>
Jack McCoy
He also revealed that his father was a racist who once hit him for dating a Polish girl . McCoy disliked his father , calling him a `` son - of - a-bitch '' ;
however , he admits he could have easily become like him . While not a nationalist , he cares enough about his heritage to be offended by a lawyer 's
insinuation that two murder suspects committed the crime because of their `` Irish temper '' . McCoy has been divorced twice ( one ex-wife having been a former
assistant ) and has an adult daughter , Rebecca , with Ellen . One of his ex-wives left him because he worked too many late nights . A gossip columnist writes
that McCoy has not seen or spoken to his daughter since 1997 , and McCoy receives an envelope containing pictures of his daughter . He does not open the
envelope ; rather , he places it in his bottom left desk drawer , next to a bottle of Jim Beam . In `` Fallout '' , the last scene shows McCoy meeting his
daughter at a restaurant .
</item 20>
=== END ITEM id=06d72ad582fbfe2e ===

=== ITEM id=344bacfe85e89838 ===
Gold sentences and facts:
Sentence 0: Lithocarpus is a genus in the beech family Fagaceae, differing from "Quercus" in the erect spikes of insect-pollinated male flowers and the short styles with punctate stigmas on the female flowers.
  Fact 0.0: Lithocarpus is a genus in the beech family Fagaceae.
  Fact 0.1: Lithocarpus differs from "Quercus" in the erect spikes of insect-pollinated male flowers.
  Fact 0.2: Lithocarpus differs from "Quercus" in the short styles with punctate stigmas on the female flowers.
Sentence 1:  It contains 17 species of shrubs and small trees that are native from southern Florida to Mexico and South America.
  Fact 1.0: Lithocarpus contains 17 species of shrubs and small trees.
  Fact 1.1: The Lithocarpus species are native from southern Florida to Mexico and South America.

Retrieved items:
<item 1>
Lophodermium
Lophodermium is a genus of fungi within the family Rhytismataceae.

 The genus contains 145 species and has a global distribution.

 Species of this genus are usually observed producing zone lines, conidiomata and ascomata on dead fallen leaves, but at least some are known to colonize living
leaves.

 In many cases they then live inside the colonized leaf as a symptomless endobiont, where they are regarded as detritivores utilising dead plant matter.

 In a few cases they may kill all or part of the leaf prematurely, and there is a substantial literature dealing with those species as plant pathogens.

 The genus infects many different plant families but with a notable concentration in the family Pinaceae; many "Lophodermium" species are restricted to a single
host genus (or even species), but some, particularly those infecting grasses, may infect several genera.

 Some are economically important plant pathogens, such as those that cause needlecast disease in European Black Pine, Scots Pine and Red Pine in forestry and
christmas tree plantations.
</item 1>

<item 2>
Eucryphia: seven mostly evergreen South American/Australian trees; classified in Cunoniaceae. Bothriochloa ischaemum: widespread grass; var. songarica invasive
in Texas. Eriogonum buckwheats: genus diverse across North America; E. heracleoides inhabits western U.S.; E. diclinum forms low mats on serpentine soils; E.
crosbyae occurs in Oregon/Nevada.
</item 2>

<item 3>
Lithocarpus glaber
Lithocarpus glaber, the Japanese oak, is a tree species in the genus "Lithocarpus" found in Japan, China and Taïwan.
</item 3>

<item 4>
Lepidozamia comprises two Australian rainforest cycads (2n=18). Orange Field, a Sri Lankan tea factory founded in 1950, makes about 500,000 kg of black tea
annually for Middle Eastern and CIS markets, sourcing from 750 smallholders. Lithocarpus has 334 accepted East/Southeast Asian species; three Java endemics
listed here are endangered, while L. glaber occurs in Japan, China and Taiwan. Oaks (Querc
</item 4>

<item 5>
Strobilanthes
Strobilanthes is a genus of about 350 species of flowering plants in the family Acanthaceae, mostly native to tropical Asia and Madagascar, but with a few
species extending north into temperate regions of Asia.

 Many species are cultivated for their 2-lipped, hooded flowers in shades of blue, pink, white and purple.

 Most are frost-tender and require protection in frost-prone areas.
</item 5>

<item 6>
Myrsine
Myrsine is a genus of flowering plants in the family Primulaceae.

 It was formerly placed in the family Myrsinaceae before this was merged into the Primulaceae.

 It is found nearly worldwide, primarily in tropical and subtropical areas.

 It contains about 200 species, including several notable radiations, such as the matipo of New Zealand and the kōlea of Hawaiʻ i (the New Zealand "black
matipo", "Pittosporum tenuifolium", is not related to "Myrsine").

 In the United States, members of this genus are known as colicwood.

 Some species, especially "M. africana", are grown as ornamental shrubs.
</item 6>

<item 7>
Duranta
Duranta is a genus of flowering plants in the verbena family, Verbenaceae.

 It contains 17 species of shrubs and small trees that are native from southern Florida to Mexico and South America.

 They are commonly cultivated as hedges and ornamental plants.
</item 7>

<item 8>
Dictyosperma
Dictyosperma is a monotypic genus of flowering plant in the palm family found in the Mascarene Islands in the Indian Ocean (Mauritius, Réunion and Rodrigues).

 The sole species, Dictyosperma album, is widely cultivated in the tropics but has been farmed to near extinction in its native habitat.

 It is commonly called princess palm or hurricane palm, the latter owing to its ability to withstand strong winds by easily shedding leaves.

 It is closely related to, and resembles, palms in the "Archontophoenix" genus.

 The genus is named from two Greek words meaning "net" and "seed" and the epithet is Latin for "white", the common color of the crownshaft at the top of the
trunk.
</item 8>

<item 9>
Lamiaceae (mint family) includes aromatic culinary, medicinal, ornamental, seed, and tuber crops. Perilla comprises cross-fertile Asian herbs, notably Korean
perilla and red or green shiso; its perilla ketone can cause fatal pulmonary edema in grazing cattle and horses. Ocimum includes basil and holy basil. Other
described mints include California’s shortspike hedgenettle and mustang mint, and western North America’s medicinal nettleleaf giant hyss
</item 9>

<item 10>
Ardisia
Ardisia (coralberry or marlberry) is a genus of flowering plants in the family Primulaceae.

 It was in the former Myrsinaceae family now recognised as the myrsine sub-family Myrsinoideae.

 They are distributed in the Americas, Asia, Australia, and the Pacific Islands, mainly in the tropics.

 There are 400 to 500 species.
</item 10>

<item 11>
Lithocarpus platycarpus
Lithocarpus platycarpus is a species of plant in the Fagaceae family.

 It is a tree endemic to Java in Indonesia.

 It is an endangered species threatened by habitat loss.

.
</item 11>

<item 12>
Lithocarpus
Lithocarpus is a genus in the beech family Fagaceae, differing from "Quercus" in the erect spikes of insect-pollinated male flowers and the short styles with
punctate stigmas on the female flowers.

 The World Checklist (see link below) accepts 334 species, though some other texts suggest as few as 100 species.

 About 100 Asian species of the genus were formerly treated in the genus "Pasania".

 All are native to east and southeast Asia.

 These Asian species do not have a well-known English vernacular name, though the generic term stone oak has been proposed.
</item 12>

<item 13>
Lithocarpus kostermansii
Lithocarpus kostermansii is a species of plant in the Fagaceae family.

 It is a tree endemic to Java in Indonesia.

 It is an endangered species threatened by habitat loss.
</item 13>

<item 14>
Cyrtanthus
Cyrtanthus is a genus of perennial, herbaceous and bulbous plants in the family Amaryllidaceae, subfamily Amaryllidoideae.
</item 14>

<item 15>
Lithocarpus crassinervius
Lithocarpus crassinervius is a species of plant in the Fagaceae family.

 It is a tree endemic to Java in Indonesia.

 It is an endangered species threatened by habitat loss.
</item 15>

<item 16>
Duranta erecta
Duranta erecta is a species of flowering shrub in the verbena family Verbenaceae, native from Mexico to South America and the Caribbean.

 It is widely cultivated as an ornamental plant in tropical and subtropical gardens throughout the world, and has become naturalized in many places.

 It is considered an invasive species in Australia, China, South Africa and on several Pacific Islands.

 Common names include golden dewdrop, pigeon berry, and skyflower.

 In Mexico, the native Nahuatl name for the plant is xcambocoché.

 In Tonga it is known as mavaetangi (tears of departure).
</item 16>

<item 17>
Cassytha
Cassytha is a genus of some two dozen species of obligately parasitic vines in the family Lauraceae.

 Superficially, and in some aspects of their ecology, they closely resemble plants in the unrelated genus "Cuscuta", the dodders.

 When fruit and flowers are absent in the field, the physical resemblance is so close that few people without technical training can tell them apart.

 In this respect and in their ecology the two genera present a spectacular example of convergent evolution.

 In its divergence from habits typical of the Lauraceae, "Cassytha" also presents examples of mosaic evolution
</item 17>

<item 18>
The entries describe diverse plants and one crab genus. Mascarene Dictyosperma album, the wind-shedding “hurricane palm,” is widely cultivated but nearly
extinct in its native range. Canary Islands Adenocarpus viscosus grows above 1,800 m. Dregea vines occur in Africa and southern Asia; Duranta shrubs and trees
are ornamental, with D. erecta invasive in several regions. Tropical Dieffenbachia are popular houseplants
</item 18>

<item 19>
Lamiaceae
or Labiatae is a family of flowering plants commonly known as the mint or deadnettle family.

 Many of the plants are aromatic in all parts and include widely used culinary herbs, such as basil, mint, rosemary, sage, savory, marjoram, oregano, hyssop,
thyme, lavender, and perilla.

 Some species are shrubs, trees (such as teak), or, rarely, vines.

 Many members of the family are widely cultivated, not only for their aromatic qualities but also their ease of cultivation, since they are readily propagated
by stem cuttings.

 Besides those grown for their edible leaves, some are grown for decorative foliage, such as "Coleus".

 Others are grown for seed, such as "Salvia hispanica" (chia), or for their edible tubers, such as "Plectranthus edulis", "Plectranthus esculentus",
"Plectranthus rotundifolius", and "Stachys affinis" (Chinese artichoke).
</item 19>

<item 20>
Lepidozamia
Lepidozamia is a genus of two species of cycad, both endemic to Australia.

 The name, derived from the Greek word lepidos, meaning scaly, refers to the scale-like structure of the stem and leaf bases.

 They are native to rainforest climates in eastern Queensland and eastern New South Wales.

 They have a chromosome number of 2n = 18.
</item 20>
=== END ITEM id=344bacfe85e89838 ===

=== ITEM id=817f7edd90960be7 ===
Gold sentences and facts:
Sentence 0: Group 3 in the periodic table Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium Silicon Phosphorus Sulfur Chlorine Argon Potassium Calcium Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton Rubidium Strontium Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium Rhodium Palladium Silver Cadmium Indium Tin Antimony Tellurium Iodine Xenon Caesium Barium Lanthanum Cerium Praseodymium Neodymium Promethium Samarium Europium Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium Lutetium Hafnium Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury ( element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium Uranium Neptunium Plutonium Americium Curium Berkelium Californium Einsteinium Fermium Mendelevium Nobelium Lawrencium Rutherfordium Dubnium Seaborgium Bohrium Hassium Meitnerium Darmstadtium Roentgenium Copernicium Nihonium Flerovium Moscovium Livermorium Tennessine Oganesson alkaline earth metals ← → group 4 IUPAC group number Name by element scandium group CAS group number ( US , pattern A-B-A ) IIIB old IUPAC number ( Europe , pattern A-B ) IIIA ↓ Period Scandium ( Sc ) 21 Transition metal 5 Yttrium ( Y ) 39 Transition metal 6 Lanthanum ( La * ) 57 Lanthanide 7 Actinium ( Ac * ) 89 Actinide * Whether the elements lutetium ( Lu ) and lawrencium ( Lr ) , in period 6 and 7 , are in group 3 is disputed . The grouping used in this article places La and Ac in group 3 , which is the most common form . For other groupings , see group 3 borders . Legend primordial element synthetic element Atomic number color : black = solid
  Fact 0.0: The periodic table has a group 3.
  Fact 0.1: The text lists the element names from Hydrogen through Oganesson.
  Fact 0.2: The text mentions alkaline earth metals.
  Fact 0.3: The article's grouping places lanthanum (La) and actinium (Ac) in group 3.
  Fact 0.4: The article says placing La and Ac in group 3 is the most common form.
  Fact 0.5: Scandium (Sc) has atomic number 21 and is a transition metal.
  Fact 0.6: Yttrium (Y) has atomic number 39, is in period 5, and is a transition metal.
  Fact 0.7: Lanthanum (La) has atomic number 57, is in period 6, and is a lanthanide.
  Fact 0.8: Actinium (Ac) has atomic number 89, is in period 7, and is an actinide.
  Fact 0.9: Whether lutetium (Lu) and lawrencium (Lr), in periods 6 and 7, are in group 3 is disputed.
  Fact 0.10: For other groupings, the article refers readers to group 3 borders.
  Fact 0.11: The scandium group has CAS group number IIIB (US pattern A-B-A).
  Fact 0.12: The scandium group has old IUPAC number IIIA (Europe pattern A-B).
  Fact 0.13: The article has a legend distinguishing primordial elements and synthetic elements.
  Fact 0.14: The article has a legend for atomic number colors, where black means solid.

Retrieved items:
<item 1>
Group 3 element
Exclusion of all elements is based on properties of earlier actinides , which show a much wider variety of chemistry ( for instance , in range of oxidation
states ) within their series than the lanthanides , and comparisons to scandium and yttrium are even less useful . However , these elements are destabilized ,
and if they were stabilized to more closely match chemistry laws , they would be similar to lanthanides as well . Also , the later actinides from californium
onwards behave more like the corresponding lanthanides , with only the valence + 3 ( and sometimes + 2 ) shown . In 2015 , IUPAC initiated a project to decide
... group 3 of the periodic table as consisting either of the elements Sc , Y , Lu and Lr , or the elements Sc , Y , La and Ac . -- IUPAC , The project is led
by Eric Scerri . Apparently , group 3 comprising 32 elements ( as older periodic tables show ) is not considered . The La and Ac variant remains the most common
in the literature , despite some calls for a change to the Lu and Lr variant .
</item 1>

<item 2>
Group 3 element
elements Transactinide elements Major actinides Minor actinides Elements Lists By : Abundance ( in humans ) Atomic properties Nuclear stability Production
Symbol Properties Atomic weight Crystal structure Electron affinity Electron configuration Electronegativity Allen Pauling Goldschmidt classification Maximum
valence Data pages Abundance Atomic radius Boiling point Critical point Density Elasticity Electrical resistivity Electron affinity Electron configuration
Electronegativity Hardness Heat capacity Heat of fusion Heat of vaporization Ionization energy Melting point Oxidation state Speed of sound Thermal conductivity
Thermal expansion coefficient Vapor pressure History Element discoveries Mendeleev 's predictions Naming Etymology controversies places scientists in East Asia
See also IUPAC nomenclature systematic element name Trivial name Dmitri Mendeleev Book Chemistry Portal Group 3 elements Scandium Sc Atomic Number : 21 Atomic
Weight : 44.955912 Melting Point : 1812 K Boiling Point : 3109 K Specific mass : 2.989 g / cm Electronegativity : 1.36 Yttrium Y Atomic Number : 39 Atomic
Weight : 88.90585 Melting Point : 1799 K Boiling Point : 3609 K Specific mass : 4.
</item 2>

<item 3>
Group 3 element
^ Jump up to : Barbalace , Kenneth . `` Periodic Table of Elements '' . Environmental Chemistry.com . Retrieved 2007 - 04 - 14 . Jump up ^ `` WebElements
Periodic Table of the Elements '' . Webelements.com . Retrieved 2010 - 04 - 03 . Jump up ^ `` Periodic Table of the Elements '' . International Union of Pure
and Applied Chemistry ( IUPAC ) . Retrieved 2010 - 04 - 03 . ^ Jump up to : `` Visual Elements '' . Royal Society of Chemistry . Retrieved 4 July 2011 . Jump up
^ Dolg , Michael . `` Lanthanides and Actinides '' ( PDF ) . Max - Planck - Institut für Physik komplexer Systeme , Dresden , Germany . CLA01 . Retrieved 4 July
2011 . Jump up ^ IUPAC ( 2015 ) . `` The constitution of group 3 of the periodic table '' . Retrieved 2016 - 11 - 10 . Jump up ^ Greenwood , N.N.
</item 3>

<item 4>
Group 3 element
Since the f - shell is nominally full in the ground state electron configuration for both of these metals , they behave most similarly to other period 6 and
period 7 transition metals compared to the other lanthanides and actinides , and thus logically exhibit properties similar to those of scandium and yttrium .
However , this resemblance in not unique to lutetium and lawrencium , but is common among all the late lanthanides and actinides . Some tables , including the
one published by IUPAC refer to all lanthanides and actinides as being in group 3 : 30 lanthanide and actinide elements together with scandium and yttrium .
Lanthanides , as electropositive trivalent metals , all have a closely related chemistry , and all show many similarities to scandium and yttrium , but they
also show additional properties characteristic of their partially filled f - orbitals which are not common to scandium and yttrium .
</item 4>

<item 5>
Group 3 element
in period 6 and 7 , are in group 3 is disputed . The grouping used in this article places La and Ac in group 3 , which is the most common form . For other
groupings , see group 3 borders . Legend primordial element synthetic element Atomic number color : black = solid Group 3 is a group of elements in the periodic
table . This group , like other d - block groups , should contain four elements , but it is not agreed what elements belong in the group . Scandium ( Sc ) and
yttrium ( Y ) are always included , but the other two spaces are usually occupied by lanthanum ( La ) and actinium ( Ac ) , or by lutetium ( Lu ) and lawrencium
( Lr ) ; less frequently , it is considered the group should be expanded to 32 elements ( with all the lanthanides and actinides included ) or contracted to
contain only scandium and yttrium . When the group is understood to contain all of the lanthanides , its trivial name is the rare - earth metals .
</item 5>

<item 6>
Group 3 element
Group 3 element - wikipedia Group 3 element Jump to : navigation , search For the other group formerly named Group III ( boron group ) , see Group 13 element .
Group 3 in the periodic table Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium Silicon Phosphorus Sulfur
Chlorine Argon Potassium Calcium Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton
Rubidium Strontium Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium Rhodium Palladium Silver Cadmium Indium Tin Antimony Tellurium Iodine Xenon Caesium
Barium Lanthanum Cerium Praseodymium Neodymium Promethium Samarium Europium Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium Lutetium Hafnium
Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury ( element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium
</item 6>

<item 7>
Group 3 element
doi : 10.1016 / B978 - 0 - 08 - 020638 - 7.50053 - 1 . Jump up ^ Barbalace , Kenneth . `` Scandium '' . Chemical Book . Retrieved 2011 - 05 - 18 . Jump up ^
Barbalace , Kenneth . `` Yttrium '' . Chemical Book . Retrieved 2011 - 05 - 18 . Jump up ^ Scerri , Eric ( 2012 ) . `` Mendeleev 's Periodic Table Is Finally
Completed and What To Do about Group ? '' . Chem. Int. 34 ( 4 ) : 28 -- 31 . doi : 10.1515 / ci. 2012.34. 4.28 . Jump up ^ IUPAC , Compendium of Chemical
Terminology , 2nd ed. ( the `` Gold Book '' ) ( 1997 ) . Online corrected version : ( 2006 -- ) `` transition element '' . ^ Jump up to : Barbalace , Kenneth .
</item 7>

<item 8>
Group 3 element
ISBN 0 - 19 - 850341 - 5 . Links to related articles ( edit ) ( hide ) Periodic table ( Large cells ) 5 6 7 8 9 10 11 12 13 14 15 16 17 18 He Li Be O Ne Na Mg
Al Si Cl Ar Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr 5 Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te Xe 6 Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm
Yb Lu Hf Ta Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn 7 Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og Alkali metal
Alkaline earth metal Lanthanide Actinide Transition metal Post - ​ transition metal Metalloid Reactive nonmetal Noble gas Unknown chemical properties Periodic
table Periodic table forms Standard 18 - column 18 - column ,
</item 8>

<item 9>
Group 3 element
In terms of chemical behaviour , and trends going down group 3 for properties such as melting point , electronegativity and ionic radius , scandium , yttrium ,
lanthanum and actinium are similar to their group 1 -- 2 counterparts . In this variant , the number of f electrons in the most common ( trivalent ) ions of the
f - block elements consistently matches their position in the f - block . For example , the f - electron counts for the trivalent ions of the first three f -
block elements are Ce 1 , Pr 2 and Nd 3 . Occurrence ( edit ) Scandium , yttrium , lanthanum , and lutetium tend to occur together with the other lanthanides (
except promethium ) in the Earth 's crust , and are often harder to extract from their ores .
</item 9>

<item 10>
Group 3 element
If lanthanum and actinium are considered group 3 elements , then element 121 , unbiunium ( Ubu ) , should be the fifth group 3 element . The element is
calculated have electronic configuration of ( Og ) 8s 8p , which is not associated with transition metals , without having a partially filled d - subshell . No
experiments have been performed to create unpenttrium , unbiunium or any element that could be considered the next group 3 element ; however , unbiunium is the
element with the lowest atomic number that has not been tried to be created and thus has chances to be , while unpenttrium , unpentpentium or any other element
considered if preceded by lawrencium is very unlikely to be created due to drip instabilities that imply that the periodic table ends soon after the island of
stability at unbihexium .
</item 10>

<item 11>
Group 3 element
Group 3 elements are mined only as a byproduct from the extraction of other elements . The metallic elements are extremely rare ; the production of metallic
yttrium is about a few tonnes , and that of scandium is in the order of 10 kg per year ; production of lutetium is not calculated , but it is certainly small .
The elements , after purification from other rare - earth metals , are isolated as oxides ; the oxides are converted to fluorides during reactions with
hydrofluoric acid . The resulting fluorides are reduced with alkaline earth metals or alloys of the metals ; metallic calcium is used most frequently . For
example : Sc O + 3 HF → 2 ScF + 3 H O 2 ScF + 3 Ca → 3 CaF + 2 Sc Biological Chemistry ( edit ) Group 3 elements are generally hard metals with low aqueous
solubility , and have low availability to the biosphere . No group 3 element has any documented biological role in living organisms . The radioactivity of the
actinides generally makes them highly toxic to living cells , causing radiation poisoning .
</item 11>

<item 12>
Lithium
Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton Rubidium Strontium Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium
Rhodium Palladium Silver Cadmium Indium Tin Antimony Tellurium Iodine Xenon Caesium Barium Lanthanum Cerium Praseodymium Neodymium Promethium Samarium Europium
Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium Lutetium Hafnium Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury ( element )
Thallium Lead Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium Uranium Neptunium Plutonium Americium Curium Berkelium Californium
Einsteinium Fermium Mendelevium Nobelium Lawrencium Rutherfordium Dubnium Seaborgium Bohrium Hassium Meitnerium Darmstadtium Roentgenium Copernicium Nihonium
Flerovium Moscovium Livermorium Tennessine Oganesson ↑ Li ↓ Na helium ← lithium
</item 12>

<item 13>
Group 3 element
Characteristics ( edit ) Chemical ( edit ) Electron configurations of the group 3 elements Z Element Electron configuration 21 scandium 2 , 8 , 9 , 2 39 yttrium
2 , 8 , 18 , 9 , 2 57 lanthanum 2 , 8 , 18 , 18 , 9 , 2 89 actinium 2 , 8 , 18 , 32 , 18 , 9 , 2 Like other groups , the members of this family show patterns in
their electron configurations , especially the outermost shells , resulting in trends in chemical behavior . However , lawrencium is an exception , since its
last electron is transferred to the 7p subshell due to relativistic effects . Most of the chemistry has been observed only for the first three members of the
group ; chemical properties of both actinium and especially lawrencium are not well - characterized . The remaining elements of the group ( scandium , yttrium ,
lutetium ) are reactive metals with high melting points ( 1541 ° C , 1526 ° C , 1652 ° C respectively ) .
</item 13>

<item 14>
Group 3 element
large cells 32 - column , large cells Alternative Alternatives Janet 's left step table Extended Extension beyond the 7th period Fricke model large cells Pyykkö
model Sets of elements By periodic table structure Groups 1 ( Alkali metals ) 2 ( Alkaline earth metals ) 5 6 7 8 9 10 11 12 13 14 15 ( Pnictogens ) 16 (
Chalcogens ) 17 ( Halogens ) 18 ( Noble gases ) Periods 5 6 7 8 + Aufbau Fricke Pyykkö Blocks s - block p - block d - block f - block g - block Aufbau principle
By metallicity Metals Alkali metals Alkaline earth metals Lanthanides Actinides Transition metals Post-transition metals Metalloids Lists of metalloids by
source Dividing line Nonmetals Reactive nonmetals Noble gases Other sets Nutritional elements Platinum - group metals ( PGM ) Rare - earth elements Refractory
metals Precious metals Coinage metals Noble metal Heavy metals Native metals Transuranium elements Transactinide elements Major actinides Minor actinides
Elements Lists By :
</item 14>

<item 15>
Group 3 element
Lanthanum and actinium are sometimes considered the remaining members of group 3 . In their most commonly encountered tripositive ion forms , these elements do
not possess any partially filled f - orbitals , thus continuing the scandium -- yttrium -- lanthanum -- actinium trend , in which all the elements have
relationship similar to that of elements of the calcium -- strontium -- barium -- radium series , the elements ' left neighbors in s - block . However ,
different behavior is observed in other d - block groups , especially in group 4 , in which zirconium , hafnium and rutherfordium share similar chemical
properties lacking a clear trend . It has however been argued that this is irrelevant because the principle of increasing basicity down the table is more
fundamental , and because the behavior of the group 3 elements is more similar to their s - block neighbors than their d - block neighbors . In other tables ,
lutetium and lawrencium are classified as the remaining members of group 3 . In these tables , lutetium and lawrencium end ( or sometimes succeed ) the
lanthanide and actinide series , respectively .
</item 15>

<item 16>
Group 3 element
They are usually oxidized to the + 3 oxidation state , even though scandium , yttrium and lanthanum can form lower oxidation states . The reactivity of the
elements , especially yttrium , is not always obvious due to the formation of a stable oxide layer , which prevents further reactions . Scandium ( III ) oxide ,
yttrium ( III ) oxide , lanthanum ( III ) oxide and lutetium ( III ) oxide are white high - temperature - melting solids . Yttrium ( III ) oxide and lutetium (
III ) oxide exhibit weak basic character , but scandium ( III ) oxide is amphoteric . Lanthanum ( III ) oxide is strongly basic . Physical ( edit ) Elements
that show tripositive ions with electronic configuration of a noble gas ( scandium , yttrium , lanthanum , actinium ) show a clear trend in their physical
properties , such as hardness . At the same time , if group 3 is continued with lutetium and lawrencium , several trends are broken . For example , scandium and
yttrium are both soft metals .
</item 16>

<item 17>
Group 3 element
( 3d'4s2 ) Scandium and its analogous are the first d - elements of thair period i.e. they are the first whose d - subs - hell of the penultimate shell being to
be filled the presency of just one electron in the d - state accounts for the stabiliry oxidation state of III in scandium and its analogous . the stable
co-ordonationv number increases in the transition from scandium to yttrium and References ( edit ) Jump up ^ van der Krogt , Peter . `` 39 Yttrium --
Elementymology & Elements Multidict '' . Elements.vanderkrogt.net . Retrieved 2008 - 08 - 06 . Jump up ^ Emsley 2001 , p. 496 Jump up ^ Gadolin , Johan ( 1794 )
. `` Undersökning af en svart tung Stenart ifrån Ytterby Stenbrott i Roslagen '' . Kongl . Vetenskaps Academiens Nya Handlingar ( in Swedish ) . 15 : 137 -- 155
.
</item 17>

<item 18>
Group 3 element
So far , no experiments were conducted to synthesize any element that could be the next group 3 element ; if lutetium and lawrencium are considered to be group
3 elements , then the next element in the group should be element 153 , unpenttrium ( Upt ) . However , after element 120 , filling electronic configurations
stops obeying Aufbau principle . According to the principle , unpenttrium should have an electronic configuration of ( Og ) 8s 5g 6f 7d and filling the 5g -
subshell should be stopped at element 138 . However , the 7d - orbitals are calculated to start being filled on element 137 , while the 5g - subshell closes
only at element 144 , after filling of 7d - subshell begins . Therefore , it is hard to calculate which element should be the next group 3 element .
Calculations suggest that unpentpentium ( Upp , element 155 ) could also be the next group 3 element .
</item 18>

<item 19>
Group 3 element
Three group 3 elements occur naturally , scandium , yttrium , and either lanthanum or lutetium . Lanthanum continues the trend started by two lighter members in
general chemical behavior , while lutetium behaves more similarly to yttrium . While the choice of lutetium would be in accordance with the trend for period 6
transition metals to behave more similarly to their upper periodic table neighbors , the choice of lanthanum is in accordance with the trends in the s - block ,
which the group 3 elements are chemically more similar to . They all are silvery - white metals under standard conditions . The fourth element , either actinium
or lawrencium , has only radioactive isotopes . Actinium , which occurs only in trace amounts , continues the trend in chemical behavior for metals that form
tripositive ions with a noble gas configuration ; synthetic lawrencium is calculated and partially shown to be more similar to lutetium and yttrium . So far ,
no experiments have been conducted to synthesize any element that could be the next group 3 element .
</item 19>

<item 20>
Group 3 element
element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium Uranium Neptunium Plutonium Americium Curium Berkelium
Californium Einsteinium Fermium Mendelevium Nobelium Lawrencium Rutherfordium Dubnium Seaborgium Bohrium Hassium Meitnerium Darmstadtium Roentgenium Copernicium
Nihonium Flerovium Moscovium Livermorium Tennessine Oganesson alkaline earth metals ← → group 4 IUPAC group number Name by element scandium group CAS group
number ( US , pattern A-B-A ) IIIB old IUPAC number ( Europe , pattern A-B ) IIIA ↓ Period Scandium ( Sc ) 21 Transition metal 5 Yttrium ( Y ) 39 Transition
metal 6 Lanthanum ( La * ) 57 Lanthanide 7 Actinium ( Ac * ) 89 Actinide * Whether the elements lutetium ( Lu ) and lawrencium ( Lr ) , in period 6 and 7 , are
in group 3 is disputed .
</item 20>
=== END ITEM id=817f7edd90960be7 ===

=== ITEM id=abe110076b0b3469 ===
Gold sentences and facts:
Sentence 0: The Edison Sault Power Canal supplies the Saint Marys Falls Hydropower Plant, a Cloverland Electric Cooperative hydroelectric plant, in Sault Ste. Marie, Michigan.
  Fact 0.0: The Edison Sault Power Canal supplies the Saint Marys Falls Hydropower Plant.
  Fact 0.1: The Saint Marys Falls Hydropower Plant is a Cloverland Electric Cooperative hydroelectric plant.
  Fact 0.2: The Saint Marys Falls Hydropower Plant is in Sault Ste. Marie, Michigan.
Sentence 1:  Excavation of the power canal began in September 1898 and was completed in June 1902.
  Fact 1.0: Excavation of the Edison Sault Power Canal began in September 1898.
  Fact 1.1: Excavation of the Edison Sault Power Canal was completed in June 1902.
Sentence 2:  The canal and hydroelectric complex were named a Historic Civil Engineering Landmark in 1983.
  Fact 2.0: The canal was named a Historic Civil Engineering Landmark in 1983.
  Fact 2.1: The hydroelectric complex was named a Historic Civil Engineering Landmark in 1983.
Sentence 3: The Cayuga–Seneca Canal is a canal in New York, United States.
  Fact 3.0: The Cayuga–Seneca Canal is a canal in New York, United States.
Sentence 4:  It is now part of the New York State Canal System.
  Fact 4.0: The Cayuga–Seneca Canal is now part of the New York State Canal System.

Retrieved items:
<item 1>
Pennsylvania Canal (Delaware Division)
The Delaware Division of the Pennsylvania Canal, more commonly called the Delaware Canal, runs for 60 mi parallel to the right bank of the Delaware River from
the entry locks near the mouth of the Lehigh River and terminal end of the Lehigh Canal at Easton south to Bristol.

 At Easton, which today is the home of The National Canal Museum, the Delaware Canal also connected with the Morris Canal built to carry anthracite coal to
energy starved New Jersey industries.

 Later, with a crossing-lock constructed at New Hope, the New Hope 'outlet lock' (1847) connected by Cable Ferry to a feeder navigation/canal at Bull's Island
along the opposite shore from Lumberville, which ran over 22 mi south along the left bank through Trenton to Bordentown, the west end of the Delaware and
Raritan Canal (1834) to New York City via New Brunswick.

 as part of the solution to the United States' first energy crisis.
</item 1>

<item 2>
Washington City Canal
The Washington City Canal operated from 1815 until the mid-1850s in Washington, D.C. The canal connected the Anacostia River, called the "Eastern Branch" at
that time, to Tiber Creek, the Potomac River, and later the Chesapeake and Ohio Canal (C&O).

 The canal fell into disuse in the late 19th century and the city government covered over or filled in various sections.
</item 2>

<item 3>
Lowell Power Canal System and Pawtucket Gatehouse
The Lowell Power Canal System is the largest power canal system in the United States, at 5.6 miles in length.

 The system's estimated output is 10,000 horsepower, operating six major canals on two levels, controlled by numerous gates.

 The system was begun in the 1790s, beginning its life as a transportation canal called the Pawtucket Canal, which was constructed to get logs from New
Hampshire down the Merrimack River to shipbuilding centers at Newburyport, Massachusetts, bypassing the 30-plus-foot drop of the Pawtucket Falls.
</item 3>

<item 4>
Power canal
A Power Canal refers to a canal used for hydraulic power generation, rather than for transport of watercraft.

 The power canal was a major factor in the Industrial revolution in New England in the 19th century.

 Most early power canals were mill races used mechanically to transfer power directly from falling water to machinery in mill buildings.

 Later, the hydraulic power generated electricity locally for the same mill factories.

 These power canals were often filled in as electricity (transported by power lines) replaced the need for local water power, and road transport needs or city
expansion needs reclaimed the land.

 Some hydraulic power canals were transformed into local electric generators, but most were closed.

 Remains of power canals can be seen in old mill towns and are often protected as historical structures today.
</item 4>

<item 5>
Erie Canal Lock 52 Complex
Erie Canal Lock 52 Complex is a national historic district located at Port Byron and Mentz in Cayuga County, New York.

 The district includes two contributing buildings (the Erie House and the blacksmith shop / mule barn); three contributing engineering structures (Erie Canal
Lock 52, culvert, and canal prism of the enlarged Erie Canal); and archaeological sites associated with the canal operations.

 Lock 52 was constructed 1849-1853 as part of the Enlarged Erie Canal program.

 It remained in operation until the rerouting of the canal under the New York State Barge Canal System in 1917.

 The Erie House was built in 1894 and is a two story frame structure that housed a saloon and hotel.
</item 5>

<item 6>
Beaver and Erie Canal
The Beaver and Erie Canal, also known as the Erie Extension Canal, was part of the Pennsylvania Canal system and consisted of three sections: the Beaver
Division, the Shenango Division, and the Conneaut Division.

 The canal ran 136 mi north–south near the western edge of the state from the Ohio River to Lake Erie through Beaver County, Lawrence County, Mercer County,
Crawford County, and Erie County, Pennsylvania.
</item 6>

<item 7>
New York State Canal Corporation
The New York State Canal Corporation is responsible for the oversight, administration and maintenance of the New York State Canal System, which consists of the
Erie Canal, Cayuga–Seneca Canal, Oswego Canal and Champlain Canal.

 It is also involved with the development and maintenance of the New York State Canalway Trail and with the general development and promotion of the Erie Canal
Corridor as both a tourist attraction and a working waterway.
</item 7>

<item 8>
Broad Street Bridge (Rochester, New York)
Erie Canal: Second Genesee Aqueduct, also known as the Broad Street Aqueduct or Broad Street Bridge, is a historic stone aqueduct located at Rochester in Monroe
County, New York.

 It was constructed in 1836-1842 and originally carried the Erie Canal over the Genesee River.

 The overall length of the aqueduct including the wings and abutments is 800 ft .

 The aqueduct is 70 ft wide and has massive parapets on either side.

 It is one of four major aqueducts in the mid-19th century Erie Canal system.

 In 1927, a roadbed was added to carry automobile traffic and named Broad Street.

 It also carried a part of the Rochester Subway.
</item 8>

<item 9>
Dundee Canal
The Dundee Canal was an industrial canal in Clifton and Passaic in Passaic County, New Jersey.

 It was built between 1858 and 1861 and ran parallel to the Passaic River.

 It supplied hydropower and water for manufacturing.

 There was interest by some members of the business community to modify the canal to support navigational uses, but the canal was never used for that purpose.
</item 9>

<item 10>
Susquehanna and Tidewater Canal
A copy of a detailed survey blueprint of the entire canal system including structures and property ownership details was donated (date unknown) by the Safe
Harbor Water Power Corporation to Millersville University (assessed on 10/06/2016 in the MU Archives at Sp.

 Coll.

 Map 386.409748 S128 Folio).

 The survey consists of 67 pages, 98 x 30 cm.

 and is undated but the assumption is the original was created while the canal was in use.
</item 10>

<item 11>
Cayuga Secondary School
Cayuga Secondary School is a secondary school located at 70 Highway 54, Cayuga, Ontario, Canada.

 It is part of the Grand Erie District School Board.

 Cayuga Secondary School opened in 1963 under the name Cayuga Technical and Commercial High School since it did not offer a grade 13 program.

 It earned secondary school status in 1970.

 The students come from J. L. Mitchener, Rainham Central, Seneca Central Seneca Unity and Oneida Central public schools, Caledonia as well as some students from
the Six Nations Reserve and from the Catholic elementary school St. Stephen's.

 The school currently has about 600 students enrolled.

 It is the home of the Warriors Football Team, The team has currently joined "Forces" With one of its two rivals(Hagersville/McKinnon) Hagersville.

 After a previous coach left after the 2015 season the two schools contacted one another and became the "Warricanes"
</item 11>

<item 12>
Susquehanna and Tidewater Canal
The Susquehanna and Tidewater Canal between Wrightsville, Pennsylvania, and Havre de Grace, Maryland, at the head of Chesapeake Bay, provided an interstate
shipping alternative to 19th-century arks, rafts, and boats plying the difficult waters of the lower Susquehanna River.

 Built between 1836 and 1840, it ran 43 mi along the west bank of the river and rendered obsolete an older, shorter canal along the east bank.

 Of its total length, 30 mi were in Pennsylvania and 13 mi in Maryland.

 Though rivalry between Philadelphia, Pennsylvania, and Baltimore, Maryland, delayed its construction, the finished canal brought increased shipments of coal
and other raw materials to both cities from Pennsylvania's interior.

 Competition from railroads was a large factor in the canal's decline after 1855.

 Canal remnants, including a lock keeper's house, have been preserved in Maryland, and locks 12 and 15 have been preserved in Pennsylvania.
</item 12>

<item 13>
New York State Canal System
The New York State Canal System (formerly known as the New York State Barge Canal) is a successor to the Erie Canal and other canals within New York.

 Currently, the 525 mi system is composed of the Erie Canal, the Oswego Canal, the Cayuga–Seneca Canal, and the Champlain Canal.

 In 2014 the system was listed as a national historic district on the National Register of Historic Places in its entirety, and in 2016 it was designated a
National Historic Landmark.
</item 13>

<item 14>
Low Bridge (song)
The popular song "Low Bridge, Everybody Down" was written in 1905 by Thomas S. Allen after Erie Canal barge traffic was converted from mule power to engine
power, raising the speed of traffic.

 Also known as "Fifteen Years on the Erie Canal", "Fifteen Miles on the Erie Canal", "Erie Canal Song", and "Mule Named Sal", the song memorializes the years
from 1825 to 1880 when the mule barges made boomtowns out of Utica, Rome, Syracuse, Rochester, and Buffalo, and transformed New York into the Empire State.

 The tune is sadly nostalgic.
</item 14>

<item 15>
Seneca River Crossing Canals Historic District
Seneca River Crossing Canals Historic District is a national historic district located at Montezuma and Tyre in Cayuga and Seneca Counties, New York.

 The district includes more than a mile of the Enlarged Erie Canal prism (built here between 1849 and 1857); towpath and heelpath; a drydock; the remains of the
Richmond (Montezuma) Aqueduct crossing the Seneca River; remnants of the original Erie Canal, built between 1817 and 1825 and including Lock #62 and piers of
the original mule bridge from that era; and a culvert that carries a stream beneath the Enlarged Erie Canal.
</item 15>

<item 16>
Pennsylvania and Ohio Canal
The Pennsylvania and Ohio Canal, also known as the P & O Canal, the Cross Cut Canal and the Mahoning Canal was a shipping canal which operated from 1840 until
1877 (though the canal was completely abandoned by 1872).

 It was unique in that it served to connect canals in two states (the Ohio and Erie Canal in Ohio and the Beaver and Erie Canal in Pennsylvania) and was funded
by private interests.
</item 16>

<item 17>
Cayuga–Seneca Canal
The Cayuga–Seneca Canal is a canal in New York, United States.

 It is now part of the New York State Canal System.
</item 17>

<item 18>
Edison Sault Power Canal
The Edison Sault Power Canal supplies the Saint Marys Falls Hydropower Plant, a Cloverland Electric Cooperative hydroelectric plant, in Sault Ste. Marie,
Michigan.

 Excavation of the power canal began in September 1898 and was completed in June 1902.

 The canal and hydroelectric complex were named a Historic Civil Engineering Landmark in 1983.
</item 18>

<item 19>
Raritan Water Power Canal
The Raritan Water Power Canal in Raritan, New Jersey was a three-mile long water power canal built during the early 1840s to power industries.

 The canal has been determined to be eligible for the National Register.

 The canal is included in Duke Island Park, as part of the Somerset County Park System.
</item 19>

<item 20>
Pennsylvania Canal (Delaware Division)
as part of the solution to the United States' first energy crisis.

 The Commonwealth of Pennsylvania built the Delaware canal to feed anthracite stone coal to energy-hungry Philadelphia as part of its transportation
infrastructure building plan known as the Main Line of Public Works—a legislative initiative creating a collection of self-reinforcing internal improvements to
commercial transportation capabilities.
</item 20>
=== END ITEM id=abe110076b0b3469 ===
