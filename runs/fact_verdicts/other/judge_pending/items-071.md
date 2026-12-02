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

=== ITEM id=cde1619d850285f4 ===
Gold sentences and facts:
Sentence 0: No . Title Featured guest Original release date `` It 's a Whole New Ball Game Now '' Barack Obama January 12 , 2018 ( 2018 - 01 - 12 ) Cold open : Letterman interviewing Obama on Late Show with David Letterman . On - location segment : Walking with Congressman John Lewis across the Edmund Pettus Bridge , site of the civil rights movement 's Bloody Sunday in 1965 . `` You Be the Newsman , I 'll Be Liz Taylor '' George Clooney February 9 , 2018 ( 2018 - 02 - 09 ) Cold open : Letterman and Clooney outside of LAX watching planes land and eating fast food . On - location segment : At the home of Nick Clooney meeting Iraqi refugee Hazim Avdal whom the Clooney family is sponsoring . `` You Know , She Has a Nobel Peace Prize '' Malala Yousafzai March 9 , 2018 ( 2018 - 03 - 09 ) Cold open : Letterman accompanies Yousafzai as she leads a tour group at Lady Margaret Hall , Oxford . On - location segment : Yousafzai continues to lead the tour group as Letterman tags along , the pair browse in the University of Oxford shop , and Letterman eats lunch with Yousafzai 's father . `` I Had a Paper Route Too '' Jay - Z April 6 , 2018 ( 2018 - 04 - 06 ) Cold open : None On - location segment : Letterman visits Shangri La Studio , speaks with music producer Rick Rubin and listens to Madison Ryann Ward recording . 5 `` TBA '' Tina Fey May 4 , 2018 6 `` TBA '' Howard Stern May 31 , 2018
  Fact 0.0: The table lists episode 1, titled 'It's a Whole New Ball Game Now', with featured guest Barack Obama, original release date January 12, 2018.
  Fact 0.1: The cold open for episode 1 has Letterman interviewing Obama on Late Show with David Letterman.
  Fact 0.2: The on-location segment for episode 1 has Letterman walking with Congressman John Lewis across the Edmund Pettus Bridge, site of the civil rights movement's Bloody Sunday in 1965.
  Fact 0.3: The table lists episode 2, titled 'You Be the Newsman, I'll Be Liz Taylor', with featured guest George Clooney, original release date February 9, 2018.
  Fact 0.4: The cold open for episode 2 has Letterman and Clooney outside of LAX watching planes land and eating fast food.
  Fact 0.5: The on-location segment for episode 2 is at the home of Nick Clooney meeting Iraqi refugee Hazim Avdal, whom the Clooney family is sponsoring.
  Fact 0.6: The table lists episode 3, titled 'You Know, She Has a Nobel Peace Prize', with featured guest Malala Yousafzai, original release date March 9, 2018.
  Fact 0.7: The cold open for episode 3 has Letterman accompanying Yousafzai as she leads a tour group at Lady Margaret Hall, Oxford.
  Fact 0.8: The on-location segment for episode 3 has Yousafzai continuing to lead the tour group while Letterman tags along.
  Fact 0.9: In the episode 3 on-location segment, the pair browse in the University of Oxford shop.
  Fact 0.10: In the episode 3 on-location segment, Letterman eats lunch with Yousafzai's father.
  Fact 0.11: The table lists episode 4, titled 'I Had a Paper Route Too', with featured guest Jay-Z, original release date April 6, 2018.
  Fact 0.12: The cold open for episode 4 is none.
  Fact 0.13: The on-location segment for episode 4 has Letterman visiting Shangri La Studio.
  Fact 0.14: In the episode 4 on-location segment, Letterman speaks with music producer Rick Rubin.
  Fact 0.15: In the episode 4 on-location segment, Letterman listens to Madison Ryann Ward recording.
  Fact 0.16: The table lists episode 5, titled 'TBA', with featured guest Tina Fey, original release date May 4, 2018.
  Fact 0.17: The table lists episode 6, titled 'TBA', with featured guest Howard Stern, original release date May 31, 2018.

Retrieved items:
<item 1>
My Next Guest Needs No Introduction with David Letterman
Seuss ' Green Eggs and Ham ( 2018 ) Harvey Street Kids ( 2018 ) Hilda ( 2018 ) Insatiable ( 2018 ) Kingdom ( 2018 ) Kiss Me First ( 2018 ) Knights of the Zodiac
: Saint Seiya ( 2018 ) La Casa de las Flores ( 2018 ) Maniac ( 2018 ) The Ballad of Buster Scruggs ( 2018 ) The Epic Tales of Captain Underpants ( 2018 ) The
Umbrella Academy ( 2018 ) Carmen Sandiego ( 2019 ) Jinn ( 2019 ) Messiah ( 2019 ) Money Heist ( season 3 , 2019 ) Tales of the City ( 2019 ) Top Boy ( season 3
, 2019 ) The Last Kids on Earth ( 2019 ) Wizards ( 2019 ) Best Worst Weekend Ever ( TBA ) Chambers ( TBA ) Cursed ( TBA ) Dead to Me ( TBA ) Fast & Furious (
TBA ) Ghoul ( TBA ) Nightflyers ( TBA ) Norm Macdonald Has a Show ( TBA ) Paradise , P.
</item 1>

<item 2>
My Next Guest Needs No Introduction with David Letterman
Washington Post . Retrieved January 13 , 2018 . Jump up ^ Leight , Elias ( February 2 , 2018 ) . `` Paul Shaffer on Writing Letterman 's Netflix Theme Song &
the Value of Humor in Pop '' . Billboard . Retrieved February 9 , 2018 . Jump up ^ Carr , Mary Kate ( April 24 , 2018 ) . `` What 's on Netflix in May : The
best shows and movies to watch this month '' . Entertainment Weekly . Retrieved April 24 , 2018 . Jump up ^ Douglas , Nick ( April 24 , 2018 ) . `` Here 's What
's Coming And Going From Netflix In May 2018 '' . Lifehacker . Retrieved April 24 , 2018 . Jump up ^ `` My Next Guest Needs No Introduction With David Letterman
: Season 1 - Rotten Tomatoes '' . Rotten Tomatoes . Retrieved January 13 , 2018 .
</item 2>

<item 3>
*My Next Guest Needs No Introduction with David Letterman* is a Netflix talk show hosted by David Letterman. Each episode features an in-depth interview with
one guest, conducted both in a studio and outside it. Directed by Michael Bonfiglio, the English-language series is produced by RadicalMedia and Worldwide
Pants, with music by Paul Shaffer. Episodes run 50–56 minutes; the series premiered January 12, 2018.
</item 3>

<item 4>
My Next Guest Needs No Introduction with David Letterman
Magic School Bus Rides Again Suburra Mindhunter Super Monsters Cuando conocí al Chapo : La historia de Kate del Castillo Beyond Stranger Things Blazing Transfer
Student The Punisher Shot in the Dark Stretch Armstrong and the Flex Fighters She 's Gotta Have It Dark Wormwood The Toys That Made Us Since 2018 The End of the
F * * * ing World My Next Guest Needs No Introduction with David Letterman Trolls : The Beat Goes On ! Llama Llama The New Legends of Monkey Altered Carbon
Dirty Money Queer Eye First Team : Juventus The Joel McHale Show with Joel McHale Ugly Delicious B : The Beginning Flint Town Girls Incarcerated A.I.C.O. -
Incarnation - Nailed It ! On My Block Wild Wild Country Alexa & Katie The Mechanism Requiem Sword Gai : The Animation Lost Song Troy : Fall of a City The Boss
Baby : Back in Business Lost in Space Aggretsuko Spy Kids : Mission Critical The Letdown Luis Miguel Continuations Arrested Development ( season 4 , 2013 ) The
Killing ( season 4 , 2014 ) Star Wars : The Clone Wars ( season 6 ,
</item 4>

<item 5>
My Next Guest Needs No Introduction with David Letterman
2017 ) Gypsy ( 2017 ) Wet Hot American Summer : Ten Years Later ( 2017 ) The Defenders ( 2017 ) Alias Grace ( 2017 ) Godless ( 2017 ) VeggieTales in the City (
2017 ) A StoryBots Christmas ( 2017 ) Damnation ( 2017 -- 18 ) Devilman Crybaby ( 2018 ) Collateral ( 2018 ) Everything Sucks ! ( 2018 ) Seven Seconds ( 2018 )
Upcoming A Little Help with Carol Burnett ( 2018 ) The Rain ( 2018 ) Safe ( 2018 ) The Break with Michelle Wolf ( 2018 ) Samantha ! ( 2018 ) The Innocents (
2018 ) 3 Below ( 2018 ) Baki ( 2018 ) Chilling Adventures of Sabrina ( 2018 ) Comedians in Cars Getting Coffee ( season 10 , 2018 ) Disenchantment ( 2018 )
Distrito Salvaje ( 2018 ) Dr.
</item 5>

<item 6>
My Next Guest Needs No Introduction with David Letterman
Rotten Tomatoes . Retrieved January 13 , 2018 . Jump up ^ `` My Next Guest Needs No Introduction With David Letterman : Season 1 - Metacritic '' . Metacritic .
Retrieved January 13 , 2018 . External links ( edit ) Official website David Letterman Television hosting The David Letterman Show ( 1980 ) Late Night with
David Letterman ( 1982 -- 1993 ) Late Show with David Letterman ( 1993 -- 2015 ) My Next Guest Needs No Introduction with David Letterman ( 2018 ) Companies The
Letterman Foundation for Courtesy and Grooming Rahal Letterman Lanigan Racing Worldwide Pants Related Dorothy Mengering Netflix original series Current Since
2013 House of Cards Orange Is the New Black Since 2014 BoJack Horseman Since 2015 Unbreakable Kimmy Schmidt Chef 's Table Daredevil Grace and Frankie Residue
Sense8 Club de Cuervos Project Mc Dinotrux Narcos Master of None Jessica Jones F Is for Family Making a Murderer Real Rob Since 2016 Degrassi : Next Class
Fuller House Lego Friends : The Power of Friendship Flaked
</item 6>

<item 7>
My Next Guest Needs No Introduction with David Letterman
18 ) Lego Bionicle : The Journey to One ( 2016 ) Netflix Presents : The Characters ( 2016 ) Chelsea ( 2016 -- 17 ) Lady Dynamite ( 2016 -- 17 ) Hibana : Spark (
2016 ) Paranoid ( 2016 ) The Get Down ( 2016 -- 17 ) StoryBots Super Songs ( 2016 ) Haters Back Off ( 2016 -- 17 ) Roman Empire : Reign of Blood ( 2016 )
Gilmore Girls : A Year in the Life ( 2016 ) Captive ( 2016 ) White Rabbit Project ( 2016 ) Dirk Gently 's Holistic Detective Agency ( 2016 -- 17 ) Crazyhead (
2016 ) Chasing Cameron ( 2016 ) Edgar Rice Burroughs ' Tarzan and Jane ( 2017 ) We 're Lalaloopsy ( 2017 ) Disjointed ( 2017 -- 18 ) Five Came Back ( 2017 )
Girlboss ( 2017 ) The Keepers ( 2017 ) Gypsy ( 2017 ) Wet Hot American Summer : Ten Years Later (
</item 7>

<item 8>
My Next Guest Needs No Introduction with David Letterman
On January 5 , 2018 , Netflix released further information about the series . It was announced that Letterman 's guests in the first season would include Barack
Obama , George Clooney , Malala Yousafzai , Jay - Z , Tina Fey , and Howard Stern . It was also announced that the series would premiere on January 12 , 2018
with Letterman 's interview with Obama . This interview was Obama 's first since leaving office . Music ( edit ) The show 's theme song and bridging music were
written and recorded by Letterman 's long - time bandleader , Paul Shaffer . Soon after it was announced publicly that Netflix had given the series an order ,
Shaffer received a phone call from Letterman asking him to work on the show . Soon after , Shaffer began to receive cuts of episodes from the first season and
he started to put music in afterwards where the director thought it was needed . In developing the sound of the show 's music , Shaffer initially looked to
Letterman for guidance .
</item 8>

<item 9>
My Next Guest Needs No Introduction with David Letterman
My Next Guest Needs No Introduction with David Letterman - wikipedia My Next Guest Needs No Introduction with David Letterman Jump to : navigation , search My
Next Guest Needs No Introduction with David Letterman Genre Talk show Directed by Michael Bonfiglio Presented by David Letterman Composer ( s ) Paul Shaffer
Country of origin United States Original language ( s ) English No. of seasons No. of episodes 4 ( list of episodes ) Production Executive producer ( s ) Justin
Wilkes Dave Sirulnick Jon Kamen Tom Keany Producer ( s ) Mary Barclay Cinematography Declan Quinn Editor ( s ) Jesse Gordon Edward A. Bishop Paul Little Running
time 50 -- 56 minutes Production company ( s ) RadicalMedia Worldwide Pants Inc . Release Original network Netflix Original release January 12 , 2018 ( 2018 -
01 - 12 ) -- present External links Official website My Next Guest Needs No Introduction with David Letterman is an American web television talk show hosted by
David Letterman . The series consists of interviews with one guest per episode both inside and outside a studio setting .
</item 9>

<item 10>
My Next Guest Needs No Introduction with David Letterman
2016 Degrassi : Next Class Fuller House Lego Friends : The Power of Friendship Flaked Lost & Found Music Studios The Ranch Kong : King of the Apes Marseille
Voltron : Legendary Defender Word Party World of Winx Stranger Things Home : Adventures with Tip & Oh Last Chance U Beat Bugs Ask the StoryBots Kulipari : An
Army of Frogs Easy Luke Cage Skylanders Academy The Crown 3 % Luna Petunia The OA Travelers Trollhunters Since 2017 One Day at a Time A Series of Unfortunate
Events Frontier Santa Clarita Diet Abstract : The Art of Design Ultimate Beastmaster Legend Quest Buddy Thunderstruck Iron Fist Julie 's Greenroom Ingobernable
13 Reasons Why Mystery Science Theater 3000 : The Return Bill Nye Saves the World Dear White People Cable Girls Spirit Riding Free Anne with an E El Chapo Free
Rein GLOW Castlevania Friends from College Ozark The Worst Witch Atypical True and the Rainbow Kingdom Greenhouse Academy The Confession Tapes American Vandal
Neo Yokio Jack Whitehall : Travels with My Father Big Mouth The Magic School Bus Rides Again Suburra Mindhunter Super Monsters Cuando conocí al Chapo :
</item 10>

<item 11>
My Next Guest Needs No Introduction with David Letterman
2017 ) Glitch ( season 2 , 2017 ) Ended Lilyhammer ( 2012 -- 14 ) Hemlock Grove ( 2013 -- 15 ) Turbo FAST ( 2013 -- 16 ) VeggieTales in the House ( 2014 -- 16 )
Marco Polo ( 2014 -- 16 ) All Hail King Julien ( 2014 -- 17 ) The Adventures of Puss in Boots ( 2015 -- 18 ) Richie Rich ( 2015 ) Bloodline ( 2015 -- 17 )
Between ( 2015 -- 16 ) Wet Hot American Summer : First Day of Camp ( 2015 ) Popples ( 2015 -- 16 ) The Mr. Peabody & Sherman Show ( 2015 -- 17 ) Care Bears and
Cousins ( 2015 -- 16 ) W / Bob & David ( 2015 ) Atelier ( 2015 ) Dawn of the Croods ( 2015 -- 17 ) Chelsea Does ( 2016 ) Love ( 2016 -- 18 ) Lego Bionicle : The
Journey to One ( 2016 ) Netflix Presents :
</item 11>

<item 12>
My Next Guest Needs No Introduction with David Letterman
`` I Had a Paper Route Too '' Jay - Z April 6 , 2018 ( 2018 - 04 - 06 ) Cold open : None On - location segment : Letterman visits Shangri La Studio , speaks
with music producer Rick Rubin and listens to Madison Ryann Ward recording . 5 `` TBA '' Tina Fey May 4 , 2018 6 `` TBA '' Howard Stern May 31 , 2018 Reception
( edit ) The first season of My Next Guest Needs No Introduction has been met with a positive response from critics . On the review aggregation website Rotten
Tomatoes , the first season holds a 80 % approval rating with an average rating of 6.4 out of 10 based on 25 reviews . Metacritic , which uses a weighted
average , assigned the season a score of 70 out of 100 based on 13 reviews , indicating `` generally favorable reviews '' . References ( edit ) Jump up ^
Andreeva , Nellie ( August 8 , 2017 ) . `` David Letterman Returns To Television With Netflix Series '' . Deadline .
</item 12>

<item 13>
My Next Guest Needs No Introduction with David Letterman
The series consists of interviews with one guest per episode both inside and outside a studio setting . The first season will consist of six episodes and will
include interviews with Barack Obama , George Clooney , Malala Yousafzai , Jay - Z , Tina Fey , and Howard Stern . Obama was the first guest on the show , with
the first episode released on Netflix on January 12 , 2018 . Contents ( hide ) 1 Production 1.1 Development 1.2 Music 2 Episodes 3 Reception 4 References 5
External links Production ( edit ) Development ( edit ) On August 8 , 2017 , it was announced that Netflix had ordered a six - episode interview series starring
David Letterman . Each hour - long episode will feature Letterman conducting a longform conversation with a single guest and in - the - field segments , in
which he will explore topics on his own . On January 5 , 2018 , Netflix released further information about the series .
</item 13>

<item 14>
My Next Guest Needs No Introduction with David Letterman
`` You Be the Newsman , I 'll Be Liz Taylor '' George Clooney February 9 , 2018 ( 2018 - 02 - 09 ) Cold open : Letterman and Clooney outside of LAX watching
planes land and eating fast food . On - location segment : At the home of Nick Clooney meeting Iraqi refugee Hazim Avdal whom the Clooney family is sponsoring .
`` You Know , She Has a Nobel Peace Prize '' Malala Yousafzai March 9 , 2018 ( 2018 - 03 - 09 ) Cold open : Letterman accompanies Yousafzai as she leads a tour
group at Lady Margaret Hall , Oxford . On - location segment : Yousafzai continues to lead the tour group as Letterman tags along , the pair browse in the
University of Oxford shop , and Letterman eats lunch with Yousafzai 's father .
</item 14>

<item 15>
The excerpt lists 22 titles, apparently Netflix series or specials, each followed by “TBA”: *My Next Guest Needs No Introduction with David Letterman*, *P.D.*,
*Quicksand*, *Raising Dion*, *Ratched*, *The Dark Crystal: Age of Resistance*, *The Eddy*, *The Forgiving Earth*, *The Good Cop*, *The Green Beret’s Guide to
Surviving the Apocalypse*, *The Haunting of Hill House*, *The Kominsky
</item 15>

<item 16>
My Next Guest Needs No Introduction with David Letterman
wikipedia.org/w/index.php?title=My_Next_Guest_Needs_No_Introduction_with_David_Letterman&oldid=838074810 '' Categories : 2010s American comedy television series
2018 American television series debuts David Letterman English - language television programs Netflix original programming Hidden categories : Pages using
infobox television with editor parameter Episode lists with unformatted air dates Talk Contents About Wikipedia Italiano Nederlands Português Edit links This
page was last edited on 24 April 2018 , at 19 : 28 . About Wikipedia
</item 16>

<item 17>
My Next Guest Needs No Introduction with David Letterman
P.D. ( TBA ) Quicksand ( TBA ) Raising Dion ( TBA ) Ratched ( TBA ) The Dark Crystal : Age of Resistance ( TBA ) The Eddy ( TBA ) The Forgiving Earth ( TBA )
The Good Cop ( TBA ) The Green Beret 's Guide to Surviving the Apocalypse ( TBA ) The Haunting of Hill House ( TBA ) The Kominsky Method ( TBA ) The Order ( TBA
) The Politician ( TBA ) The Prince of Peoria ( TBA ) The Spy ( TBA ) The Witcher ( TBA ) Tidelands ( TBA ) Tuca & Bertie ( TBA ) Unbelievable ( TBA ) V - Wars
( TBA ) Wanderlust ( TBA ) Watership Down ( TBA ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 17>

<item 18>
My Next Guest Needs No Introduction with David Letterman
2014 ) Star Wars : The Clone Wars ( season 6 , 2014 ) Trailer Park Boys ( seasons 8 -- 11 , 2014 -- 17 ) DreamWorks Dragons ( seasons 3 -- 8 , 2015 -- 18 )
Longmire ( seasons 4 -- 6 , 2015 -- 17 ) Justin Time ( season 3 , 2016 ) Black Mirror ( seasons 3 -- 4 , 2016 -- 17 ) Lovesick ( seasons 2 -- 3 , 2016 -- 18 )
The Last Kingdom ( season 2 , 2017 ) Glitch ( season 2 ,
</item 18>

<item 19>
Netflix’s *My Next Guest Needs No Introduction* marked David Letterman’s return to television with six hour-long episodes combining in-studio interviews and
field segments. Announced in August 2017, the first season featured Barack Obama (premiered January 12, 2018), George Clooney, Malala Yousafzai, Jay-Z, Tina
Fey, and Howard Stern. The season received generally favorable reviews: 80% on Rotten Tomatoes and 70/
</item 19>

<item 20>
Netflix announced that *My Next Guest Needs No Introduction with David Letterman* would premiere January 12, 2018, with Barack Obama—his first interview since
leaving office—as its first guest. Season-one guests also included George Clooney, Malala Yousafzai, Jay-Z, Tina Fey, and Howard Stern. Paul Shaffer composed
the theme and score, drawing on Muscle Shoals soul and using piano, organ, and bass. Obama’s episode included Letterman walking the Edmund
</item 20>
=== END ITEM id=cde1619d850285f4 ===

=== ITEM id=da042fd45c483768 ===
Gold sentences and facts:
Sentence 0: `` Like a Boss '' is a song written and recorded by comedy hip hop troupe The Lonely Island for their debut studio album Incredibad . The song is a parody of the first official single from Slim Thug 's first album Already Platinum , also named `` Like a Boss '' . The song had multiple versions , including an audio - only that did not have the celebrity interviewer and a clean version that was produced in both audio and video . In 2011 it was also subject to a lawsuit from the producers of the song who claimed they never received proper compensation for their work .
  Fact 0.0: Like a Boss is a song.
  Fact 0.1: Like a Boss was written and recorded by the comedy hip hop troupe The Lonely Island.
  Fact 0.2: The Lonely Island recorded Like a Boss for their debut studio album Incredibad.
  Fact 0.3: Like a Boss is a parody of the first official single from Slim Thug's first album Already Platinum.
  Fact 0.4: The first official single from Slim Thug's first album Already Platinum is also named Like a Boss.
  Fact 0.5: Like a Boss had multiple versions.
  Fact 0.6: One version of Like a Boss was audio-only and did not have the celebrity interviewer.
  Fact 0.7: Like a Boss had a clean version that was produced in both audio and video.
  Fact 0.8: In 2011 Like a Boss was subject to a lawsuit.
  Fact 0.9: The 2011 lawsuit over Like a Boss was from the producers of the song.
  Fact 0.10: The producers of Like a Boss claimed they never received proper compensation for their work.

Retrieved items:
<item 1>
Industrial and organizational psychology
Contingency - focused approaches ( edit ) Of the 3 approaches to leadership , contingency - focused approaches have been the most prevalent over the past 30
years . Contingency - focused theories base a leader 's effectiveness on their ability to assess a situation and adapt their behavior accordingly . These
theories assume that an effective leader can accurately `` read '' a situation and skillfully employ a leadership style that meets the needs of the individuals
involved and the task at hand . A brief introduction to the most prominent contingency - focused theories will follow . Fiedler 's Contingency Theory holds that
a leader 's effectiveness depends on the interaction between their characteristics and the characteristics of the situation . Path -- Goal Theory asserts that
the role of the leader is to help his or her subordinates achieve their goals . To effectively do this , leaders must skillfully select from four different
leadership styles to meet the situational factors . The situational factors are a product of the characteristics of subordinates and the characteristics of the
environment . The Leader - Member Exchange ( LMX ) Model focuses on how leader -- subordinate relationships develop .
</item 1>

<item 2>
Factory
49 -- 61 Hales , C ( 1999 ) `` Why do managers do what they do ? Reconciling evidence and theory in accounts of managerial processes '' , British Journal of
Management , v 10 n4 , pp. 335 -- 50 Mintzberg , H ( 1994 ) `` Rounding out the Managers job '' , Sloan Management Review , v 36 n 1 pp. 11 -- 26 . Rodrigues ,
C ( 2001 ) `` Fayol 's 14 principles then and now : A plan for managing today 's organizations effectively '' , Management Decision , v 39 n10 , pp. 880 -- 89
Twomey , D.F. ( 2006 ) `` Designed emergence as a path to enterprise '' , Emergence , Complexity & Organization , Vol. 8 Issue 3 , pp. 12 -- 23 McDonald , G (
2000 ) Business ethics : practical proposals for organisations Journal of Business Ethics . v 25 ( 2 ) pp. 169 -- 85 External links ( edit ) Look up factory in
Wiktionary , the free dictionary . Wikimedia Commons has media related to Factories .
</item 2>

<item 3>
Like a Boss
In 2011 it was also subject to a lawsuit from the producers of the song who claimed they never received proper compensation for their work . Contents ( hide ) 1
Song 2 Video 3 Popularity 4 Lawsuit 5 Censorship 6 References 7 External links Song ( edit ) `` Like a Boss '' premiered as a Saturday Night Live Digital Short
on April 4 , 2009 . In the song , Andy Samberg is a businessman , evidently in middle management , having a performance review . The reviewer asks him to
describe the things he does in an average day , and does so for the remainder of the song in his trademark aggressive style while repeating the lyric `` like a
boss '' after every activity . He first lists activities which are fairly mundane , such as communicating to bigger bosses in corporate headquarters , approving
memorandums , remembering birthdays , leading a workshop , and promoting synergy . However , the song takes a foul turn after he mentions his female subordinate
Deborah , whom he repeatedly pursues , rejecting him , causing him to `` swallow sadness '' , face a sexual harassment lawsuit and be passed up for a promotion
.
</item 3>

<item 4>
Industrial and organizational psychology
The Leader - Member Exchange ( LMX ) Model focuses on how leader -- subordinate relationships develop . Generally speaking , when a subordinate performs well or
when there are positive exchanges between a leader and a subordinate , their relationship is strengthened , performance and job satisfaction are enhanced , and
the subordinate will feel more commitment to the leader and the organization as a whole . Vroom - Yetton - Jago Model focuses on decision making with respect to
a feasibility set which is composed of the situational attributes . In addition to the contingency - focused approaches mentioned , there has been a high degree
of interest paid to three novel approaches that have recently emerged . The first is transformational leadership , which posits that there are certain
leadership traits that inspire subordinates to perform beyond their capabilities . The second is transactional leadership , which is most concerned with keeping
subordinates in - line with deadlines and organizational policy . This type of leader fills more of a managerial role and lacks qualities necessary to inspire
subordinates and induce meaningful change . And the third is authentic leadership which is centered around empathy and a leader 's values or character .
</item 4>

<item 5>
Like a Boss
The video ends with the giant fish delivering the final words `` like a boss . '' Video ( edit ) The video features Seth Rogen , recording over the vocals done
by Akiva Schaffer on the single. The video adds additional visuals not included with the words of the song . It ends with Samberg 's tombstone being shown (
which has the epitaph `` He was da Best '' ) , and a skeptical Rogen trying to confirm some of the more bizarre events with Samberg . The `` bomb the Russians
'' part shows Samberg attacking St. Basil 's Cathedral . The video features brief cameo appearances from Saturday Night Live writer John Mulaney as the worker
that Samberg micromanages , Casey Wilson as the woman giving Samberg the memo , Kristen Wiig as Samberg 's office crush Debra , Jason Sudeikis as Samberg 's
boss and Bill Hader as the man on whom Samberg performs fellatio . It also features Jorma Taccone as the man giving him the lawsuit , and Akiva Schaffer selling
him the gun . Abby Elliott and Bobby Moynihan can be seen in the video as background dancers .
</item 5>

<item 6>
Culture of Australia
The value of mateship is sourced in the difficulty of subduing the land . Unlike other cultures based on a nurturing landscape that they seek to protect from
others , Australian settlers experienced great hardship and had to support each other in order to survive . The battle against the elements led to the nickname
of a member of Australia 's working class being the `` Aussie battler '' . An aspect of the mateship culture on language is that Australians have a propensity
for the diminutive forms of names e.g. Hargrave → Hargie ; Wilkinson → Wilko ; John → Johnno ; David → Davo ; Hogan → Hoges ; James → Jimmy → Jim → Jimbo . This
is a display of affection and acceptance rather than belittlement . One result of the prevalence of the `` mateship '' culture is that Australian society is
stringently anti-hierarchical . Australians are expected to behave with humility and not think of themselves as better than their peers . Any disloyalty to
their `` mates '' is treated harshly , and is known as the tall poppy syndrome , where people who grow greater than their peers are harshly criticised as being
narcissistic , or `` up themselves '' .
</item 6>

<item 7>
Industrial and organizational psychology
Behaviors associated with the category of consideration include showing subordinates they are valued and that the leader cares about them . An example of a
consideration behavior is showing compassion when problems arise in or out of the office . Behaviors associated with the category of initiating structure
include facilitating the task performance of groups . One example of an initiating structure behavior is meeting one - on - one with subordinates to explain
expectations and goals . The final leader - focused approach is power and influence . To be most effective a leader should be able to influence others to behave
in ways that are in line with the organization 's mission and goals . How influential a leader can be depends on their social power or their potential to
influence their subordinates . There are six bases of power : coercive power , reward power , legitimate power , expert power , referent power , and
informational power . A leader can use several different tactics to influence others within an organization . These common tactics include : rational persuasion
, inspirational appeal , consultation , ingratiation , exchange , personal appeal , coalition , legitimating , and pressure .
</item 7>

<item 8>
Like a Boss
The ensuing depression leads to him binge drinking vodka and defecating on Deborah 's desk . The activities Samberg 's character describes become more and more
bizarre , such as calling a sex line , `` cry ( ing ) deeply '' , demanding a refund , attempting suicide with a gun only to back out in fear , vomiting on
Deborah 's desk , jumping out of a window , `` suck ( ing ) a dude 's dick '' , purchasing cocaine , crashing his car , `` suck ( ing ) his own dick , '' eating
chicken strips , castrating himself , blacking out in a sewer , meeting a giant fish which he evidently `` fucks its brains out '' , turning into a jet , ``
bombing the Russians '' , crashing into the sun , and finally dying . Everything described is done `` like a boss . '' It ends with the reviewer trying to
confirm some of the more bizarre events with Samberg , who confirms that he does daily chop off his testicles and die , but denies ever having said he fellates
himself . While Samberg then keeps repeating the words `` I 'm the boss , '' the reviewer leaves the room , understandably annoyed and disgusted .
</item 8>

<item 9>
Like a Boss
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 9>

<item 10>
Like a Boss
TV Guide.com . Retrieved 23 June 2014 . Jump up ^ Kaufman , Gill . `` ' SNL , ' Andy Samberg Sued By Producers over ' Like A Boss ' - MTV '' . MTV News .
Retrieved 11 July 2014 . External links ( edit ) Beard , Lanford ( November 8 , 2011 ) . `` NBC , Andy Samberg sued for copyright infringement '' .
Entertainment Weekly . Retrieved November 8 , 2011 . Original video : `` Like a Boss '' on YouTube Censored video : `` Like a Boss - Clean Version '' on YouTube
Video and Song Lyrics : `` Like a Boss '' Lonely Island 's Song Page : `` Like a Boss '' ( hide ) The Lonely Island Andy Samberg Akiva Schaffer Jorma Taccone
Discography Studio albums Incredibad Turtleneck & Chain The Wack Album Popstar : Never Stop Never Stopping Singles `` Dick in a Box '' `` Jizz in My Pants '' ``
I 'm on a Boat '' `` I Just Had Sex '' `` The Creep '' `` We 're Back ! ''
</item 10>

<item 11>
Like a Boss
`` Jack Sparrow '' `` 3 - Way ( The Golden Rule ) '' `` YOLO '' `` Spring Break Anthem '' `` Hugs '' Other songs `` Lazy Sunday '' `` Like a Boss '' `` Cool
Guys Do n't Look at Explosions '' `` Everything Is Awesome '' Film Hot Rod ( 2007 ) Popstar : Never Stop Never Stopping ( 2016 ) Television SNL Digital Shorts
Party Over Here Book Retrieved from `` https://en.wikipedia.org/w/index.php?title=Like_a_Boss&oldid=816720124 '' Categories : The Lonely Island songs 2009
singles Saturday Night Live sketches Comedy rap songs Hidden categories : Wikipedia introduction cleanup from January 2015 All pages needing cleanup Articles
covered by WikiProject Wikify from January 2015 All articles covered by WikiProject Wikify Articles needing additional references from February 2011 All
articles needing additional references Articles with multiple maintenance issues Articles with hAudio microformats Articles needing additional references from
January 2015 Talk Contents About Wikipedia Nederlands Simple English Edit links This page was last edited on 23 December 2017 , at 06 : 20 . Text is available
under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 11>

<item 12>
Like a Boss
Louis filed charges against Andy Samberg and Co. , NBC Universal and Universal Republic Records . At the root of the suit was the claim that Monique `` Foxx
StarStrukk '' Hines and Aleric `` Rick Tha Rular '' Banks submitted the audio track for `` Like a Boss '' along with the audio track that would become another
hit for The Lonely Island , `` Shy Ronnie '' . The duo claimed that , through a mutual connection in 2008 , they knew Samberg and submitted their tracks for
inclusion in the upcoming debut album , Incredibad . The Lonely Island then recorded their own lyrics on top of the audio track to create the songs . The duo
from StarStrukk productions claimed that they were never compensated properly for their work , both in money and recognition / notoriety . Banks claimed that
originally he signed an agreement giving him a 50 % ownership of the song , given his position as writer and producer . According to his lawsuit , he received a
response from Universal Music Group that gave him only a 25 % interest in `` Like a Boss . ''
</item 12>

<item 13>
Like a Boss
Banks , however , claims that he has yet to see any sort of a royalty for the song . Another track from the duo was later featured on the band 's 2011 album
Turtleneck & Chain in the song `` Shy Ronnie 2 : Ronnie & Clyde . '' Censorship ( edit ) This section does not cite any sources . Please help improve this
section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2015 ) ( Learn how and when to remove this
template message ) On the NBC version of this digital short , the part where Andy has a gun in his mouth and whines , `` Oh fuck , man , I ca n't fuckin ' do it
. Shit ! '' had the shot of Andy with the gun in his mouth shortened and redubbed the line to , `` Oh crap , man , I ca n't effin ' do it . Ugh ! ! ''
References ( edit ) Jump up ^ Van Dril , Eric ( 5 April 2009 ) . `` ' SNL ' Digital Short : ' Like A Boss ' ( With Video ) '' .
</item 13>

<item 14>
Like a Boss
Like a Boss - wikipedia Like a Boss Jump to : navigation , search ( hide ) This article has multiple issues . Please help improve it or discuss these issues on
the talk page . ( Learn how and when to remove these template messages ) This article 's lead section does not adequately summarize key points of its contents .
Please consider expanding the lead to provide an accessible overview of all important aspects of the article . Please discuss this issue on the article 's talk
page . ( January 2015 ) This article needs additional citations for verification . Please help improve this article by adding citations to reliable sources .
Unsourced material may be challenged and removed .
</item 14>

<item 15>
Like a Boss
Unsourced material may be challenged and removed . ( February 2011 ) ( Learn how and when to remove this template message ) ( Learn how and when to remove this
template message ) `` Like a Boss '' Song by The Lonely Island featuring Seth Rogen from the album Incredibad Recorded 2008 Genre Comedy hip hop Length 1 : 46
Label Universal Republic Records Songwriter ( s ) Andy Samberg , Akiva Schaffer , Jorma Taccone , A. Banks Producer ( s ) Rick tha Rular Incredibad track
listing `` Shrooms ( skit ) '' ( 9 ) `` Like a Boss '' ( 10 ) `` We Like Sportz '' ( 11 ) `` Like a Boss '' is a song written and recorded by comedy hip hop
troupe The Lonely Island for their debut studio album Incredibad . The song is a parody of the first official single from Slim Thug 's first album Already
Platinum , also named `` Like a Boss '' . The song had multiple versions , including an audio - only that did not have the celebrity interviewer and a clean
version that was produced in both audio and video .
</item 15>

<item 16>
List of The Flash episodes
8 8 `` Flash vs. Arrow '' Glen Winter Story by : Greg Berlanti & Andrew Kreisberg Teleplay by : Ben Sokolowski & Brooke Eikmeier December 2 , 2014 ( 2014 - 12 -
02 ) 3J5358 4.34 Eddie proposes a task force to hunt down the Flash . A new metahuman , Roy Bivolo , shows up with the ability to send people into an
uncontrollable rage , and uses his ability to rob a bank . Oliver Queen informs Barry that he and his team are tracking a killer who uses lethal boomerangs .
Barry and Oliver agree to team - up and catch each other 's targets . Barry decides to go after Bivolo by himself . Bivolo uses his abilities on Barry ; but
because of Barry 's powers it makes the effects last longer . Oliver tries to stop Barry , and the two engage in a fight until Wells and Joe use colored strobe
light to reset Barry 's emotional state . Afterward , Barry and Oliver capture Bivolo and place him in the prison at S.T.A.R. Labs .
</item 16>

<item 17>
Women's Health Initiative
Jump up ^ `` Good News at Fred Hutch '' . Fred Hutch . Jump up ^ `` Women 's Health Initiative receives AACR Team Science Award '' . EurekAlert ! . Jump up ^
Banks , E ; Canfell , K ( Jul 1 , 2009 ) . `` Invited Commentary : Hormone therapy risks and benefits -- The Women 's Health Initiative findings and the
postmenopausal estrogen timing hypothesis '' . American Journal of Epidemiology. 170 ( 1 ) : 24 -- 8 . doi : 10.1093 / aje / kwp113 . PMID 19468078 . Jump up ^
Prentice , R.L. ; Manson , J.E. ; Langer , R.D. ; Anderson , G.L. ; Pettinger , M. ; Jackson , R.D. ; Johnson , K.C. ; Kuller , L.H. ; Lane , D.S.
</item 17>

<item 18>
Like a Boss
`` ' SNL ' Digital Short : ' Like A Boss ' ( With Video ) '' . The Ripcord . Archived from the original on 11 April 2009 . Retrieved 2014 - 06 - 21 . Jump up ^
`` Google Trends - websearch interest : like a boss - Worldwide , 2004 - present '' . Google Trends . Jump up ^ `` Twitter / search - # likeaboss '' .
Twitter.com . Jump up ^ `` like a boss on Tumblr '' . Tumblr.com . Jump up ^ `` # likeaboss '' . Facebook.com . Jump up ^ `` Like a BUS ! Playlist '' .
Youtube.com . Jump up ^ `` Like A Boss : SNL Digital Short ( VIDEO ) '' . The Huffington Post . 6 May 2009 . Retrieved 2014 - 06 - 23 . Jump up ^ DiNunno , Gina
. `` Today 's News : Our Take - Seth Rogen and Andy Samberg in SNL Digital Short `` Like a Boss '' `` . TV Guide.com . Retrieved 23 June 2014 .
</item 18>

<item 19>
Industrial and organizational psychology
For instance , an employee who sabotages another employee 's work may do so because of lax supervision ( environment ) and underlying psychopathology ( person )
that work in concert to result in the counterproductive behavior . There is evidence that an emotional response ( e.g. , anger ) to job stress ( e.g. , unfair
treatment ) can motivate CWBs . The forms of counterproductive behavior with the most empirical examination are ineffective job performance , absenteeism , job
turnover , and accidents . Less common but potentially more detrimental forms of counterproductive behavior have also been investigated including violence and
sexual harassment . Leadership ( edit ) Main article : Leadership In I / O psychology , leadership can be defined as a process of influencing others to agree on
a shared purpose , and to work towards shared objectives . A distinction should be made between leadership and management . Managers process administrative
tasks and organize work environments . Although leaders may be required to undertake managerial duties as well , leaders typically focus on inspiring followers
and creating a shared organizational culture and values . Managers deal with complexity , while leaders deal with initiating and adapting to change .
</item 19>

<item 20>
Like a Boss
Abby Elliott and Bobby Moynihan can be seen in the video as background dancers . Popularity ( edit ) Prior to the release of the video on Saturday Night Live ,
the term `` Like a Boss '' was not often searched for or used in social context . Though it was indeed searched for prior to the release of the video , the term
clearly spiked at release and peaked on Google in April 2009 , hitting a 100 on the Google Trend chart . It has also become popular on social media sites such
as Twitter Tumblr , and Facebook , where it is a popular hashtag to cite a task completed , goal achieved or successful action that someone is proud of doing .
It has also led to parody videos such as `` Like a Bus '' , where a bus is shown flying through traffic and often bad weather conditions with no regard or
slowing for the bad conditions . On 22 October 2012 , `` Like A Boss '' surpassed 100 million views . The video was featured by The Huffington Post , and TV
Guide . Lawsuit ( edit ) In November 2011 a production team from St. Louis filed charges against Andy Samberg and Co. , NBC Universal and Universal Republic
Records .
</item 20>
=== END ITEM id=da042fd45c483768 ===

=== ITEM id=dc4bad4643542180 ===
Gold sentences and facts:
Sentence 0: In Moulmein , the narrator -- Orwell , writing in the first person -- is a police officer during a period of intense anti-European sentiment . Although his intellectual sympathies lie with the Burmese , his official role makes him a symbol of the oppressive imperial power . As such , he is subjected to constant baiting and jeering by the local people .
  Fact 0.0: In Moulmein, the narrator is a police officer.
  Fact 0.1: The narrator is Orwell.
  Fact 0.2: Orwell writes in the first person.
  Fact 0.3: The narrator is a police officer during a period of intense anti-European sentiment.
  Fact 0.4: The narrator's intellectual sympathies lie with the Burmese.
  Fact 0.5: The narrator's official role makes him a symbol of the oppressive imperial power.
  Fact 0.6: The narrator is subjected to constant baiting and jeering by the local people.
  Fact 0.7: The narrator is subjected to this baiting because of his role as a symbol of imperial power.
Sentence 1: The essay describes the experience of the English narrator , possibly Orwell himself , called upon to shoot an aggressive elephant while working as a police officer in Burma . Because the locals expect him to do the job , he does so against his better judgment , his anguish increased by the elephant 's slow and painful death . The story is regarded as a metaphor for British imperialism , and for Orwell 's view that `` when the white man turns tyrant it is his own freedom that he destroys . ''
  Fact 1.0: The essay describes the experience of the English narrator.
  Fact 1.1: The narrator is possibly Orwell himself.
  Fact 1.2: The narrator is called upon to shoot an aggressive elephant.
  Fact 1.3: The narrator is working as a police officer in Burma when he is called upon to shoot the elephant.
  Fact 1.4: The locals expect the narrator to shoot the elephant.
  Fact 1.5: The narrator shoots the elephant against his better judgment.
  Fact 1.6: The narrator's anguish is increased by the elephant's slow and painful death.
  Fact 1.7: The story is regarded as a metaphor for British imperialism.
  Fact 1.8: The story is regarded as a metaphor for Orwell's view that when the white man turns tyrant it is his own freedom that he destroys.

Retrieved items:
<item 1>
Shooting an Elephant
He remarks in the first sentence , `` I was hated by large numbers of people -- the only time in my life that I have been important enough for this to happen to
me . '' Only with the expectation of a killing do the locals find him `` momentarily worth watching . '' He describes how , as a police officer , he was often a
target for mockery from the locals , as was any European who provided an easy target . In contrast to his description of the natives as `` little beasts '' ,
the narrator labels the elephant as a `` great beast '' , suggesting he holds it in higher esteem than the locals . This is somewhat paradoxical , however , as
the narrator 's own job is demeaning and forces him to see `` the dirty work of the Empire at close quarters '' . The narrator singles out `` Buddhist priests
'' -- persons synonymous with peace and goodwill -- to be `` the worst of all '' and comments on how he would gladly `` drive a bayonet into a Buddhist priest
's guts '' . Having killed the elephant , the narrator considers how he was glad it killed the `` coolie '' as that gave him full legal backing .
</item 1>

<item 2>
Shooting an Elephant
Kenny shooting an elephant in similar circumstances . When one biographer questioned Orwell 's wife , Sonia Brownell , she replied , `` Of course he shot a
fucking a ( sic ) elephant . He said he did . Why do you always doubt his word ! '' See also ( edit ) Burmese Days Chunee George Orwell bibliography Musth Such
, Such Were the Joys References ( edit ) ^ Jump up to : Runciman , David . Political Hypocrisy : The Mask of Power , from Hobbes to Orwell and Beyond .
Princeton University Press , 2010 , pp. 182 -- 183 . ^ Jump up to : Orwell , George . `` Shooting an Elephant '' , The Literature Network , accessed April 17 ,
2011 . Jump up ^ George Orwell : A Life ^ Jump up to : Larkin , Emma ( 2005 ) . Finding George Orwell in Burma ( First American ed . ) . New York : The Penguin
Press . ISBN 1 - 59420 - 052 - 1 . Jump up ^ `` Elements of Fiction and Total Effect in Shooting an Elephant by George Orwell ( 2004 ) '' .
</item 2>

<item 3>
Shooting an Elephant
The essay finishes with him wondering if they will even understand his motive for having killed the elephant as he merely wished to salvage his pride .
Conscience ( edit ) The narrator 's conscience plagues him greatly as he finds himself trapped between the `` hatred of the empire ( he ) served '' and his ``
rage against the evil - spirited little beasts who tried to make ( his ) job impossible . '' He claims that he is `` all for the Burmese and all against the
British '' and goes on to say that `` feelings like these are the normal by - products of imperialism ; ask any Anglo - Indian official , if you can catch him
off duty . '' This creates a sense of empathy from the imperialists for the natives , but as they treat their conquerors badly , they start to feel less guilty
and so treat them badly once more . Film adaptation ( edit ) In 2015 , `` Shooting an Elephant '' was adapted into a short film by director Juan Pablo Rothie
and Academy Award nominated writer Alec Sokolow . The film was shot entirely on location in Nepal starring Barry Sloane as Eric Blair . Fact or fiction ( edit )
The degree to which the story is fiction has been disputed .
</item 3>

<item 4>
Shooting an Elephant
After inquiring as to the elephant 's behavior and delaying for some time , he shoots the elephant several times , wounding it but unable to kill it . The
narrator then leaves the beast , unable to be in its presence as it continues to suffer . He later learns that it was stripped , nearly to the bone , within
hours . His elderly colleagues agree that killing the elephant was the best thing to do , but the younger ones believe that it was worth more than the Indian it
killed . The narrator then wonders if they will ever understand that he did it `` solely to avoid looking a fool . '' Themes ( edit ) Imperialism ( edit ) An
anti-imperialist writer , Orwell promotes the idea that , through imperialism , both conqueror and conquered are destroyed . Orwell clearly states his
displeasure with colonial Britain : `` I had already made up my mind that imperialism was an evil thing ... I was all for the Burmese and all against their
oppressors , the British . '' The narrator perceives that the conqueror is not in control , but it is rather the will of the people that governs his actions .
</item 4>

<item 5>
George Orwell’s 1936 essay “Shooting an Elephant,” first published in *New Writing*, recounts a British police officer in colonial Burma who shoots a rampaging
elephant after a crowd’s expectations override his judgment. Though the elephant has become calm, he wounds it and leaves it to die slowly, acting chiefly to
avoid ridicule. The episode critiques imperialism: rulers oppress the colonized but also surrender their own freedom to maintain authority. Whether the account
is autobiographical or fictional remains disputed.
</item 5>

<item 6>
Shooting an Elephant
`` Moulmein used to be full of elephants ... '' ( employed to ) haul logs in the timber firms . `` Ordinary tamed elephants have been part of Burmese life for
centuries , ... the rare and revered white elephant , is believed in Buddhist legend to be a symbol of purity and power . '' By the time Orwell moved to
Moulmein , in 1926 , `` ... he was most probably ambivalent about the colonial state of which he was a part . The Kipling - inspired romance of the Raj had been
worn thin by the daily realities of his job in which , ... he witnessed ' the dirty work of Empire at close quarters ' . '' Orwell writes how he was trapped
between his own resentment towards the Empire and the Burmese people 's resentment towards him . As a member of the ruling power , he is cornered into doing
what the `` natives '' expect of him : `` He wears a mask , and his face grows to fit it . '' `` Events ( edit ) A passport photo of Orwell , taken during his
time in the Burmese police force .
</item 6>

<item 7>
The Green Mile (novel)
Despite believing himself to be an `` Enlightenment '' man , he displays prejudice in his stance on `` Negroes '' and tries to convince Paul of John Coffey 's
guilt . Elaine Connelly -- A friend of Paul in the present - day nursing home where he tells his story . She is later revealed to be the grandmother of the
Speaker of the Georgia House of Representatives , using this position to scare Brad Dolan from harassing Paul . Homer Cribus -- The Sheriff of Trapingus County
, where the murders of the Detterick twins took place . Despite playing no part in apprehending John Coffey , he later shows up at the execution . An outspoken
Baptist with strong racial prejudice and immensely overweight , he later succumbs to a heart attack while having sex with a 17 - year - old African American in
his office . Rob McGee -- The Deputy Sheriff of Trapingus County , who led the search party which found John Coffey . While displaying strong doubt about Coffey
's guilt after being shown signs of innocence by Paul Edgecombe , he is still powerless to call for an appeal as he is subordinate to Sheriff Cribus , whom he
allegedly hopes to succeed .
</item 7>

<item 8>
Shooting an Elephant
Literature : An Examination of Gulliver 's Travels '' ( 1946 ) `` The Prevention of Literature '' ( 1946 ) `` Riding Down from Bangor '' ( 1946 ) `` Second
Thoughts on James Burnham '' ( 1946 ) `` Some Thoughts on the Common Toad '' ( 1946 ) `` Why I Write '' ( 1946 ) `` Lear , Tolstoy and the Fool '' ( 1947 ) ``
The English People '' ( 1947 ) `` Such , Such Were the Joys '' ( 1952 ) Collections `` As I Please '' ( 1943 -- 1947 ) `` London Letters '' ( 1941 -- 1946 )
Betrayal of the Left ( 1941 ) Inside the Whale and Other Essays ( 1940 ) Critical Essays ( 1946 ) Related Searchlight Books Secker and Warburg Victor Gollancz
Ltd Eileen O'Shaughnessy Sonia Orwell Orwell 's list ( 1949 ) Eric & Us Why Orwell Matters Orwell Award Orwell Prize Orwellian Retrieved from ``
https://en.wikipedia.org/w/index.
</item 8>

<item 9>
Shooting an Elephant
Selected Writings . Heinemann Educational Books . ISBN 0 - 435 - 13675 - 5 . Orwell , George ( 1969 ) ( 1957 ) . Inside the Whale and other essays . ISBN 0 - 14
- 001185 - 4 . ( hide ) George Orwell Bibliography Novels Burmese Days ( 1934 ) A Clergyman 's Daughter ( 1935 ) Keep the Aspidistra Flying ( 1936 ) Coming Up
for Air ( 1939 ) Animal Farm ( 1945 ) Nineteen Eighty - Four ( 1949 ) Nonfiction Down and Out in Paris and London ( 1933 ) The Road to Wigan Pier ( 1937 )
Homage to Catalonia ( 1938 ) Essays `` A Hanging '' ( 1931 ) `` The Spike '' ( 1931 ) `` Bookshop Memories '' ( 1936 ) `` Shooting an Elephant '' ( 1936 ) ``
Spilling the Spanish Beans '' ( 1937 ) `` Boys ' Weeklies '' ( 1940 ) `` Inside the Whale '' ( 1940 ) `` My Country Right or Left '' (
</item 9>

<item 10>
Shooting an Elephant
Fact or fiction ( edit ) The degree to which the story is fiction has been disputed . In his biography of Orwell , George Orwell : A Life , Bernard Crick cast
doubt on the idea that Orwell himself actually shot an elephant . No independent account of Orwell 's actions has been found and there was no official record of
the incident , which was unusual considering the destruction of valuable property . Peter Davison , the editor of Orwell 's Complete Works , includes an
interview with George Stuart , a contemporary of Orwell in Burma , who said that Orwell was transferred to Kathar as punishment for shooting an elephant . `` An
elephant was considered a valuable asset to any timber firm ... and Orwell would have been severely reprimanded for such unnecessary slaughter . It was not long
after the incident that he was transferred from Moulmein to a quiet post in Upper Burma called Katha . '' Davison also includes in the complete works a news
item from the Rangoon Gazette , March 22 , 1926 which describes a Major E.C. Kenny shooting an elephant in similar circumstances .
</item 10>

<item 11>
Shooting an Elephant
Retrieved 2011 - 10 - 08 . Jump up ^ `` Orwell still matters : Shooting an Elephant '' . rogalinski.com.pl -- Journalist blog . July 22 , 2011 . Archived from
the original on May 19 , 2012 . Retrieved 2011 - 10 - 02 . ^ Jump up to : `` Staloysius : Shooting an Elephant analysis '' . Archived from the original on 2012
- 04 - 06 . Retrieved 2011 - 10 - 08 . Jump up ^ `` Oppapers : Shooting an Elephant analysis '' . Retrieved 2011 - 10 - 10 . Jump up ^ `` Shooting an Elephant
'' . IMDb . September 9 , 2014 . Retrieved February 21 , 2015 . Further reading ( edit ) Shooting an Elephant `` Audio Version of Shooting an Elephant '' Audio
version of `` Shooting an Elephant '' read by Patrick E. McLean Orwell , George ( 1968 ) ( 1958 ) . Selected Writings . Heinemann Educational Books .
</item 11>

<item 12>
Shooting an Elephant
As ruler , he notes that it is his duty to appear resolute , with his word being final . I perceived in this moment that when the white man turns tyrant it is
his own freedom that he destroys . He becomes a sort of hollow , posing dummy , the conventionalized figure of a sahib . For it is the condition of his rule
that he shall spend his life in trying to impress the `` natives , '' and so in every crisis he has got to do what the `` natives '' expect of him . He wears a
mask , and his face grows to fit it . I had got to shoot the elephant . I had committed myself to doing it when I sent for the rifle . A sahib has got to act
like a sahib ; he has got to appear resolute , to know his own mind and do definite things . To come all that way , rifle in hand , with two thousand people
marching at my heels , and then to trail feebly away , having done nothing -- no , that was impossible . The crowd would laugh at me . And my whole life , every
white man 's life in the East , was one long struggle not to be laughed at .
</item 12>

<item 13>
Shooting an Elephant
Although it is not the narrator 's wish to shoot the elephant , and even though he holds a weapon far beyond the technological capabilities of the natives , his
will is not his own and , due to their expectation , he realises that he must shoot the elephant ; `` I was only an absurd puppet pushed to and fro by the will
of those yellow faces behind . '' Reflectively , the narrator realises that being forced to impose strict laws and to shoot the elephant -- he states his
feelings against the act , but submits after comprehending he `` had got to shoot the elephant '' -- illustrates an inherent problem of hegemony : `` when the
white man turns tyrant it is his own freedom that he destroys . '' By enforcing the strict British rule , he is forfeiting his freedom while concurrently
oppressing the Burmese . Conqueror and conquered ( edit ) The narrator 's situation throughout the essay is one of little prospect or prominence . He comments
on how , even though he is of the ruling class , he finds himself either largely ignored by the Burmese people or hated .
</item 13>

<item 14>
Shooting an Elephant
After Orwell 's death in 1950 , the essay was republished several times , including in Shooting an Elephant and Other Essays ( 1950 ) , Inside the Whale and
Other Essays ( 1957 ) , and Selected Writings ( 1958 ) . Contents ( hide ) 1 Context 2 Events 3 Themes 3.1 Imperialism 3.2 Conqueror and conquered 3.3
Conscience 4 Film adaptation 5 Fact or fiction 6 See also 7 References 8 Further reading Context ( edit ) Britain conquered Burma over a period of 62 years (
1823 -- 1886 ) , during which three Anglo - Burmese wars took place , and incorporated it into its Indian Empire . It was administered as a province of India
until 1937 , when it became a separate , self - governing colony , attaining its independence on January 4 , 1948 . With a strong interest in the lives of the
working class , Orwell -- born in India to a middle - class family , but brought up in Britain -- held the post of assistant superintendent in the British
Indian Imperial Police in Burma from 1922 to 1927 .
</item 14>

<item 15>
Shooting an Elephant
Shooting an elephant - wikipedia Shooting an elephant Jump to : navigation , search `` Shooting an Elephant '' Cover of first anthology publication Author
George Orwell Country United Kingdom Genre ( s ) Unknown whether fiction or non-fiction Published in New Writing Publication date 1936 `` Shooting an Elephant
'' is an essay by George Orwell , first published in the literary magazine New Writing in late 1936 and broadcast by the BBC Home Service on 12 October 1948 .
The essay describes the experience of the English narrator , possibly Orwell himself , called upon to shoot an aggressive elephant while working as a police
officer in Burma . Because the locals expect him to do the job , he does so against his better judgment , his anguish increased by the elephant 's slow and
painful death . The story is regarded as a metaphor for British imperialism , and for Orwell 's view that `` when the white man turns tyrant it is his own
freedom that he destroys . '' Orwell spent some of his life in Burma in a position akin to that of the narrator , but the degree to which his account is
autobiographical is disputed , with no conclusive evidence to prove it to be fact or fiction .
</item 15>

<item 16>
Shooting an Elephant
) `` Inside the Whale '' ( 1940 ) `` My Country Right or Left '' ( 1940 ) `` England Your England '' ( 1941 ) `` The Lion and the Unicorn : Socialism and the
English Genius '' ( 1941 ) `` The Art of Donald McGill '' ( 1940 ) `` Poetry and the Microphone '' ( 1943 ) `` Raffles and Miss Blandish '' ( 1944 ) `` Good Bad
Books '' ( 1945 ) `` Notes on Nationalism '' ( 1945 ) `` Books v. Cigarettes '' ( 1946 ) `` Confessions of a Book Reviewer '' ( 1946 ) `` Decline of the English
Murder '' ( 1946 ) `` A Good Word for the Vicar of Bray '' ( 1946 ) `` How the Poor Die '' ( 1946 ) `` The Moon Under Water '' ( 1946 ) `` A Nice Cup of Tea ''
( 1946 ) `` Pleasure Spots '' ( 1946 ) `` Politics and the English Language '' ( 1946 ) `` The Politics of Starvation '' ( 1946 ) `` Politics vs.
</item 16>

<item 17>
Shooting an Elephant
wikipedia.org/w/index.php?title=Shooting_an_Elephant&oldid=825385267 '' Categories : Essays by George Orwell 1936 essays Works originally published in British
magazines Works originally published in literary magazines Hidden categories : Pages using deprecated image syntax Talk Contents About Wikipedia Dansk Deutsch
Español Esperanto עברית Svenska 中文 Edit links This page was last edited on 13 February 2018 , at 02 : 41 . About Wikipedia
</item 17>

<item 18>
Sing (2016 American film)
Shy teenage elephant Meena fails her audition out of stage fright , while Ash 's boyfriend Lance is dismissed from the contest . Rosita is paired with another
contestant , an exuberant pig named Gunter , for a dance routine . Although Buster discovers the flyers show a prize of $100,000 ( money he does not have ) , he
remains optimistic . Buster convinces Eddie to arrange a visit with Eddie 's grandmother , former opera singer and theater actress Nana Noodleman , to persuade
her to sponsor the prize money . She is hesitant to contribute but agrees to see a private screening of the show . Encouraged by her grandfather , Meena tries
to ask Buster for another chance , but becomes his stage hand instead . When one of the acts quits , and another is injured , Meena is added as an act . The
performers ' individual problems begin to hinder rehearsals : Rosita flounders in her dance routine with Gunter , after having been distracted by her parenting
duties that have fallen into disarray .
</item 18>

<item 19>
*The Deer Hunter* is described as a parable about three steelworkers facing extraordinary circumstances and the burden of defeat in an unworthy war. It suggests
soldiers may preserve self-respect by portraying the enemy as inhuman and the conflict as hopelessly unequal. Its depiction of North Vietnamese guards forcing
American POWs to play Russian roulette evokes that inhumanity; viewers’ sympathy for prisoners who break completes the allegory, which some veterans found
valid.
</item 19>

<item 20>
Shooting an Elephant
In Moulmein , the narrator -- Orwell , writing in the first person -- is a police officer during a period of intense anti-European sentiment . Although his
intellectual sympathies lie with the Burmese , his official role makes him a symbol of the oppressive imperial power . As such , he is subjected to constant
baiting and jeering by the local people . After receiving a call regarding a normally tame elephant 's rampage , the narrator , armed with a . 44 caliber
Winchester rifle and riding on a pony , goes to the town where the elephant has been seen . Entering one of the poorest quarters , he receives conflicting
reports and contemplates leaving , thinking the incident is a hoax . The narrator then sees a village woman chasing away children who are looking at the corpse
of an Indian whom the elephant has trampled and killed . He sends an order to bring an elephant rifle and , followed by a group of roughly a few thousand people
, heads toward the paddy field where the elephant has rested in its tracks . Although he does not want to kill the elephant now that it seems peaceful , the
narrator feels pressured by the demand of the crowd for the act to be carried out .
</item 20>
=== END ITEM id=dc4bad4643542180 ===
