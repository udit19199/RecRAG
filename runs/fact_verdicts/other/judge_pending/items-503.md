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

=== ITEM id=8842b47bfe746644 ===
Gold sentences and facts:
Sentence 0: Daren Maxwell Kagasoff ( KA - guh - sawf ) ( born September 16 , 1987 ) is an American actor . He is known for starring as Ricky Underwood on the ABC Family teen drama series The Secret Life of the American Teenager from 2008 to 2013 .
  Fact 0.0: Daren Maxwell Kagasoff is pronounced KA-guh-sawf.
  Fact 0.1: Daren Maxwell Kagasoff was born September 16, 1987.
  Fact 0.2: Daren Maxwell Kagasoff is an American actor.
  Fact 0.3: Daren Maxwell Kagasoff is known for starring as Ricky Underwood.
  Fact 0.4: Daren Maxwell Kagasoff starred as Ricky Underwood on The Secret Life of the American Teenager.
  Fact 0.5: The Secret Life of the American Teenager is an ABC Family teen drama series.
  Fact 0.6: Daren Maxwell Kagasoff starred on The Secret Life of the American Teenager from 2008 to 2013.

Retrieved items:
<item 1>
Krysten Alyce Ritter (born December 16, 1981) is an American actress, model, musician, and author from Pennsylvania. After beginning her career in modeling, she
became known for playing Jane Margolis in *Breaking Bad*, Chloe in *Don’t Trust the B— in Apartment 23*, and Jessica Jones in Marvel’s *Jessica Jones* and *The
Defenders*. Her film credits include *27 Dresses*, *Confessions of a Shopaholic*, and *
</item 1>

<item 2>
Krysten Ritter
Ritter at the 2017 San Diego Comic - Con In early February 2011 , Ritter joined the cast of the ABC sitcom Do n't Trust the B -- -- in Apartment 23 , playing
the title role of Chloe , a New York City party girl and con artist who tries to rip off her new roommates after they move in , but who ends up befriending and
`` mentoring '' one of the applicants . The series was canceled on January 22 , 2013 after two seasons . On February 15 , 2013 , it was reported that Ritter
would star as Nora in the NBC comedy pilot Assistance , based on Leslye Headland 's play of the same name . However , it was confirmed in January 2014 that the
pilot would not be picked up to series . On July 9 , 2013 , it was announced that Ritter would star in Jake Hoffman 's directorial debut , Asthma , which
centers on the indie rock scene in New York City . It was announced on February 20 , 2014 that Ritter would star on NBC 's astronaut - themed comedy pilot
Mission Control as aerospace engineer Dr. Mary Kendricks .
</item 2>

<item 3>
Josh Stewart
After Third Watch was cancelled , Stewart started filming a movie entitled Lenexa , 1 Mile ( released on DVD as Full Count ) , alongside William Baldwin ,
Michael Beach , Jennifer Hall , Timothy Ryan Hensel , Chris Klein , Austin Nichols , Jason Ritter , Michael Rooker , and Paul Wesley . This was also the
directing debut of Jason Wiles . After filming wrapped , Stewart began filming a new television series starring Courteney Cox Arquette entitled Dirt , for the
FX Network , where he played the character of Holt McLaren . On June 8 , 2008 , Cox Arquette announced that Dirt had been cancelled . During the 2010 - 2011
season , he appeared as Joshua in ABC 's No Ordinary Family . Most recently Josh Stewart has been on the USA Network series Shooter ( TV series ) ( season 2 ) .
He plays opposite Ryan Phillippe 's character Bob Lee Swagger . Josh portrays Solotov , a Chechen master sniper with whom Bob Lee has tangled with . A show
based on the 2007 film of the same name and the novel `` Point of Impact '' by Stephen Hunter .
</item 3>

<item 4>
Daren Kagasoff
The film was released in October 2014 . In September 2014 , Kagasoff joined the cast of the Red Band Society , a comedy - drama series on Fox for the 2014 -- 15
American television season developed by Margaret Nagle . He had a recurring role playing Kara 's love interest , Hunter Cole . The series premiered on September
17 , 2014 and was canceled after one season . Filmography ( edit ) Television and film roles Year Title Role Notes 2008 -- 2013 Secret Life of the American
Teenager , The The Secret Life of the American Teenager Richard `` Ricky '' Underwood Main role 2014 Ouija Trevor Film 2014 Blue Daren Web series ; 2 episodes
2014 Delirium Alex Sheathes Unsold television pilot ( FOX ) 2014 Stalker Eric Bates Episode : Pilot 2014 -- 2015 Red Band Society Hunter Cole Recurring role , 7
episodes 2015 Paradise Pictures Wyatt Osborne Unsold television pilot ( USA ) 2017 S.W.A.T.
</item 4>

<item 5>
Daren Kagasoff
Daren Kagasoff - wikipedia Daren Kagasoff Jump to : navigation , search Daren Kagasoff At the Twilight premiere Daren Maxwell Kagasoff ( 1987 - 09 - 16 )
September 16 , 1987 ( age 30 ) Encino , California , U.S. Occupation Actor Years active 2008 -- present Daren Maxwell Kagasoff ( KA - guh - sawf ) ( born
September 16 , 1987 ) is an American actor . He is known for starring as Ricky Underwood on the ABC Family teen drama series The Secret Life of the American
Teenager from 2008 to 2013 . Contents ( hide ) 1 Early life 2 Career 3 Filmography 4 Awards and nominations 5 References 6 External links Early Life ( edit )
Kagasoff was born in Encino , California to Elise Kagasoff ( née Levy ) and Barry Kagasoff , a diamond merchant . He is the middle of three children ; he has an
older brother , Justin , and a younger sister , Natalie .
</item 5>

<item 6>
Krysten Ritter
The Starz comedy - drama centers on a group of out - patient suicide survivors . She starred opposite Ben Barnes in the 2011 comedy film Killing Bono as the
manager of an Irish band . Directed by Nick Hamm , the film is based on Killing Bono : I Was Bono 's Doppleganger , a book about the early days of the Irish
rock band U2 . Beginning in January 2010 , the film 's shoot lasted for six weeks and moved from Belfast to London before returning to Belfast . Ritter starred
alongside Alicia Silverstone in the comedy horror film Vamps , written and directed by Amy Heckerling . She plays a New York City socialite turned into a
vampire by a vampire queen ( Sigourney Weaver ) . She also stars in the 2011 independent comedy film Life Happens , with Kate Bosworth and Rachel Bilson .
Co-written by Ritter with director Kat Coiro , the film is about two best friends dealing with the pregnancy and subsequent motherhood of Ritter 's character .
</item 6>

<item 7>
Krysten Ritter
The The Last International Playboy Ozzy 2008 27 Dresses Gina the goth 2008 What Happens in Vegas Kelly 2009 Glock Beretta Short film 2009 Confessions of a
Shopaholic Suze Cleath - Stuart She 's Out of My League Patty How to Make Love to a Woman Lauren 2011 Killing Bono Gloria 2011 Life Happens Kim Also writer and
co-producer 2011 Margaret Shopgirl 2012 BuzzKill Nicole 2012 Vamps Stacy Daimen 2012 Refuge Amy 2014 Listen Up Philip Melanie 2014 Veronica Mars Gia Goodman
2014 Asthma Ruby 2014 Search Party Christy 2014 Big Eyes DeAnn 2017 Hero , The The Hero Lucy Television ( edit ) Year Title Role Notes Whoopi Brynn Episode : ``
The Squatters '' One Life to Live Kay 4 episodes Law & Order Tracy Warren Episode : `` Everybody Loves Raimondo 's '' Tanner on Tanner Saleswoman 2 episodes
2005 Jonny Zero Quinn Episode : `` Pilot '' 2005 -- 2006 Veronica Mars Gia Goodman Recurring role ; 8 episodes 2006 Bedford Diaries ,
</item 7>

<item 8>
Krysten Ritter
Ritter told Philadelphia Style that she felt her `` outgoing and bubbly and funny '' personality as a performer helped her transition into acting naturally by
letting her entertain the casting people . She won several bit film roles starting in 2001 , and then played a 1950s art history student in Julia Roberts ' Mona
Lisa Smile ( 2003 ) . In 2006 , she appeared in All This Intimacy , a two - act , Off - Broadway play by Rajiv Joseph , at the Second Stage Theatre . Ritter
signed on to star in the premiere of Zach Braff 's play , All New People , at Second Stage Theatre . Anna Camp , David Wilson Barnes and Justin Bartha
co-starred in the production under the direction of Peter DuBois . Ritter had a number of guest starring roles on television , and appeared on the second season
of Veronica Mars , playing Gia Goodman , the daughter of mayor Woody Goodman ( Steve Guttenberg ) . Ritter guest - starred on Gilmore Girls for eight episodes
from 2006 to 2007 as Rory Gilmore 's friend , Lucy .
</item 8>

<item 9>
Daren Kagasoff
^ Jump up to : Ng , Philiana ( 3 June 2013 ) . `` ' Secret Life of the American Teenager ' : Daren Kagasoff on Series Finale ( Exclusive Video ) '' . The
Hollywood Reporter . Retrieved 24 February 2015 . Jump up ^ Hibberd , James ( 8 May 2013 ) . `` Fox rejects ' Delirium ' pilot starring Emma Roberts '' .
Entertainment Weekly . Retrieved 8 May 2013 . Jump up ^ Goldberg , Lesley ( 25 February 2013 ) . `` Fox 's ' Delirium ' Finds Co-Lead in ' Secret Life of the
American Teenager ' Star '' . The Hollywood Reporter . Retrieved 24 February 2015 . Jump up ^ The Deadline Team ( 4 December 2013 ) . `` Daren Kagasoff Joins '
Ouija ' '' . Deadline.com . Retrieved 5 February 2014 . Jump up ^ Thompson , Avery ( 12 November 2014 ) .
</item 9>

<item 10>
Daren Kagasoff
Kagasoff graduated from Montclair Preparatory High School in 2005 where he played on his school 's baseball team . While attending school at San Francisco State
University , Kagasoff decided to become an actor . Career ( edit ) After deciding to return to Los Angeles , Kagasoff landed the lead role in a local theater
production of Suburbia , a play that the eponymous 1996 film was based upon . After studying acting , he began auditioning for television and film roles .
During one of his first auditions , he impressed producer Brenda Hampton so much that she hand - picked him to star as Ricky Underwood in the ABC Family series
The Secret Life of the American Teenager . The show ran for five seasons . It was announced on February 24 , 2013 that Kagasoff had been cast as Alex in the Fox
pilot Delirium , based on the novel by Lauren Oliver . However , the pilot was not picked up to series . Kagasoff co-starred as Trevor in the supernatural
horror film Ouija , directed by Stiles White and co-written by Juliet Snowden and White . The film was released in October 2014 .
</item 10>

<item 11>
Stranger Things
As casting was started immediately after Netflix greenlit the show , and prior to the scripts being fully completed , this allowed some of the actor 's takes on
the roles to reflect into the script . The casting of the young actors for Will and his friends had been done just after the first script was completed , and
subsequent scripts incorporated aspects from these actors . The brothers said Modine provided significant input on the character of Dr. Brenner , whom they had
not really fleshed out before as they considered him the hardest character to write for given his limited appearances within the narrative . In October 2016 ,
it was announced that Schnapp and Keery had been promoted to the main cast for the second season , after each recurring in the first season , and that Sadie
Sink and Dacre Montgomery would join the main cast as Max and Billy , respectively . Ryder , Harbour , Wolfhard , Brown , Matarazzo , McLaughlin , Dyer and
Heaton also return for the season . Sean Astin as Bob Newby and Paul Reiser as Sam Owens are also part of the main cast in the season .
</item 11>

<item 12>
High School Musical 2
Taylor McKessie ( Monique Coleman ) is Gabriella 's best friend . She is also friends with Kelsi Nielsen and Martha Cox and is dating Chad . She is captain of
the school Scholastic Decathlon team . She has a summer job at Lava Springs as an Activities Coordinator . Thomas Fulton ( Mark L. Taylor ) is the manager of
Lava Springs . Coach Jack Bolton ( Bart Johnson ) is Troy 's father and East High 's basketball coach . Darby Evans ( Jessica Tuck ) is Sharpay and Ryan 's
mother and president of the Lava Springs Board . Vance Evans ( Robert Curtis Brown ) is Sharpay and Ryan 's father . Ms. Darbus ( Alyson Reed ) is the stern
drama teacher at East High . Zeke Baylor ( Chris Warren Jr . ) is friends with Troy and Chad and plays for the basketball team . Jason Cross ( Ryne Sanborn ) is
friends with Troy , Chad , and Zeke and plays on the basketball team . Kelsi Nielsen ( Olesya Rulin ) is friends with Gabriella and Taylor and a pianist and
composer .
</item 12>

<item 13>
Daren Kagasoff (born September 16, 1987, in Encino, California) is an American actor. After playing baseball in high school and attending San Francisco State
University, he pursued acting. He is best known as Ricky Underwood in ABC Family’s *The Secret Life of the American Teenager* (2008–2013), a role that earned
him a 2009 Teen Choice Award. His other credits include the film *Ouija* (2014),
</item 13>

<item 14>
Krysten Ritter
She has also had roles in the television series Gravity , ' Til Death , Veronica Mars , Gossip Girl , and The Blacklist , and has appeared in films such as What
Happens in Vegas ( 2008 ) , 27 Dresses ( 2008 ) , Confessions of a Shopaholic ( 2009 ) , She 's Out of My League ( 2010 ) , Veronica Mars ( 2014 ) , and Big
Eyes ( 2014 ) . Contents ( hide ) 1 Early life 2 Career 2.1 Modeling 2.2 Acting 2.3 Other ventures 3 Personal life 4 Filmography 4.1 Film 4.2 Television 4.3 Web
4.4 Music videos 5 Discography 6 Bibliography 7 Accolades 8 References 9 External links Early life ( edit ) Ritter was born in Bloomsburg , Pennsylvania , the
daughter of Garry Ritter and Kathi Taylor . She was raised on a farm outside Shickshinny , Pennsylvania , where her mother , stepfather and sister live ; her
father lives in nearby Benton .
</item 14>

<item 15>
Krysten Ritter
Ritter described her character Carol , Lily 's sister , as `` the outcast '' , and `` an ' 80s Sunset Strip rocker '' to Access Hollywood . The series was not
picked up by the network for the 2009 -- 10 season . Ritter co-starred as Jane Margolis on the second season of AMC 's drama series Breaking Bad , and starred
in the film How to Make Love to a Woman ( 2009 ) , based on a best - selling book by adult film star Jenna Jameson . She also co-starred with Jason Behr in the
independent film The Last International Playboy ( 2009 ) , as Ozzy , a drug addict . Ritter sold a television pilot that she wrote based on her experiences as a
model , named Model Camp . She appeared in the comedy web series Woke Up Dead in 2009 , playing Cassie alongside Jon Heder as Drex . In 2010 , Ritter starred in
the television series Gravity alongside Ivan Sergei , Ving Rhames , and Rachel Hunter , playing the sharp and quirky Lily . The Starz comedy - drama centers on
a group of out - patient suicide survivors .
</item 15>

<item 16>
Krysten Ritter
8 episodes 2006 Bedford Diaries , The The Bedford Diaries Erin Kavenaugh 2 episodes 2006 -- 2007 Gilmore Girls Lucy Recurring role ; 8 episodes 2006 -- 2007 '
Til Death Allison Stark 5 episodes 2006 Justice Eva Episode : `` Christmas Party '' 2007 Big Day Ellen Episode : `` The Ceremony '' 2009 -- 2010 Breaking Bad
Jane Margolis Recurring role ; 9 episodes 2009 Gossip Girl Young Carol Rhodes Episode : `` Valley Girls '' Gravity Lily Champagne Main role ; 10 episodes 2011
Love Bites Cassie Episode : `` Firsts '' 2012 -- 2013 Do n't Trust the B -- -- in Apartment 23 Chloe Lead role ; 26 episodes 2013 Robot Chicken Dana Polk (
voice ) Episode : `` Immortal '' 2013 Cleveland Show , The The Cleveland Show Gina ( voice ) Episode : `` California Dreamin ' ( All the Cleves Are Brown ) ''
2013 Eric Andre Show , The The Eric Andre Show Herself Episode : `` Krysten Ritter ; Dominic Monaghan '' 2014 Blacklist ,
</item 16>

<item 17>
Daren Kagasoff
Gordon Episode : `` Imposters '' Awards and nominations ( edit ) Year Award Work Result 2009 Teen Choice Award Choice TV Breakout Star : Male The Secret Life of
the American Teenager Nominated 2009 Teen Choice Award Choice Summer TV Star : Male The Secret Life of the American Teenager Won Teen Choice Award Choice TV
Actor : Drama The Secret Life of the American Teenager Nominated Teen Choice Award Teen Choice Award The Secret Life of the American Teenager Nominated 2011
Teen Choice Award Choice TV Actor : Drama The Secret Life of the American Teenager Nominated 2012 Teen Choice Award Choice Summer TV Star : Male The Secret Life
of the American Teenager Nominated References ( edit ) Jump up ^ `` Daren Maxwell Kagasoff - California , Birth Index '' . FamilySearch . Retrieved 24 February
2015 . Jump up ^ `` Barry H Kagasoff mentioned in the record of Barry H Kagasoff and Elise Levy '' . FamilySearch . Retrieved 24 February 2015 . Jump up ^
Matsushita , Elaine ( 22 March 2009 ) .
</item 17>

<item 18>
Alex P. Keaton
Alex spends the first two seasons of the series preparing to attend Princeton University . While he is attending an on - campus interview , Mallory , who tagged
along to pay a surprise visit to her boyfriend , Jeff , who was attending Princeton , has an emotional crisis when she finds Jeff is seeing another woman .
Ultimately , Alex chooses to tend to Mallory rather than complete his interview , thus destroying any possibility of attending Princeton and getting into the
Ivy League . Alex receives a scholarship to fictional Leland University , which is located close enough for Alex to continue to live at home and commute .
Keaton excels at Leland University and teaches an economics course as a teaching assistant . Alex also holds a disdain for nearby Grant College ( which Mallory
later attends ) , and goes as far as mocking their classes . While attending Leland , he has two serious girlfriends . His first was artist / feminist , Ellen
Reed ( Tracy Pollan , whom Fox later married ) . After they break up , Keaton pursues a liberal psychology student with feminist leanings , Lauren Miller , who
was played by Courteney Cox .
</item 18>

<item 19>
Josh Stewart
William LaMontagne Jr . Recurring role , 11 episodes 2008 Raising the Bar Dan Denton Episode : `` Hang Time '' ER Daniel Episode : `` Under Pressure '' 2009 CSI
: Miami Colin Astor Episode : `` Smoke Gets in Your CSI 's '' Southland Vid Holmes Episode : `` Unknown Trouble '' The Mentalist Harlan McAdoo Episode : `` The
Scarlett Letter '' Ghost Whisperer Robert Wharton Episode : `` Living Nightmare '' 2010 -- 11 No Ordinary Family Joshua Recurring role , 14 episodes 2012 Grimm
Bill Episode : `` The Bottle Imp '' The Walking Dead : Cold Storage Chase Web series , 4 episodes 2016 Lewis and Clark Reuben Field Pre-production , television
miniseries 2017 - present Shooter Solotov Recurring role References ( edit ) Jump up ^ `` Josh Stewart : Credit Listings '' . TV.com . Archived from the
original on December 2 , 2009 . Retrieved May 27 , 2009 . ^ Jump up to : `` Josh Stewart Featured Star on New FX Show Dirt '' . WVWC.edu . January 11 , 2007 .
</item 19>

<item 20>
Krysten Ritter
She also played the first iteration of Allison Stark on the Fox sitcom ' Til Death ( which eventually had four actresses play that role through its run ) .
Ritter at the premiere of 27 Dresses in January 2008 Ritter continued working in film , often cast as the best friend of the lead character . In 2008 , she had
supporting roles in the romantic comedies What Happens in Vegas and 27 Dresses . She co-starred in the 2009 film Confessions of a Shopaholic as Suze , the best
friend of Isla Fisher 's character . Ritter spent three months shooting She 's Out of My League in Pittsburgh in 2008 . She played Patty , the cynical best
friend of Alice Eve 's character Molly . Ritter was cast as a young Carol Rhodes in an episode of The CW 's teen drama series Gossip Girl titled `` Valley Girls
'' , which aired May 11 , 2009 . The episode was a backdoor pilot for a proposed spin - off series of the same title , set in 1980s Los Angeles , that would
chronicle the teenage years of the character Lily van der Woodsen .
</item 20>
=== END ITEM id=8842b47bfe746644 ===

=== ITEM id=a7e4e2f22fc9b17e ===
Gold sentences and facts:
Sentence 0: John Kingsley "Joe" Orton (1 January 1933 – 9 August 1967) was an English playwright and author.
  Fact 0.0: John Kingsley Orton, known as Joe Orton, was born on 1 January 1933.
  Fact 0.1: Joe Orton died on 9 August 1967.
  Fact 0.2: Joe Orton was an English playwright.
  Fact 0.3: Joe Orton was an English author.
Sentence 1:  His public career was short but prolific, lasting from 1964 until his death three years later.
  Fact 1.0: Joe Orton's public career was short but prolific.
  Fact 1.1: Joe Orton's public career lasted from 1964 until his death.
  Fact 1.2: Joe Orton died three years after his public career began in 1964.
Sentence 2:  During this brief period he shocked, outraged, and amused audiences with his scandalous black comedies.
  Fact 2.0: During his brief public career, Joe Orton shocked audiences with his scandalous black comedies.
  Fact 2.1: During his brief public career, Joe Orton outraged audiences with his scandalous black comedies.
  Fact 2.2: During his brief public career, Joe Orton amused audiences with his scandalous black comedies.
Sentence 3:  The adjective "Ortonesque" is sometimes used to refer to work characterised by a similarly dark yet farcical cynicism.
  Fact 3.0: The adjective 'Ortonesque' is sometimes used to refer to work characterised by a dark yet farcical cynicism.
  Fact 3.1: The cynicism is similarly dark yet farcical.
Sentence 4: Henry James, OM ((1843--)15 1843 – (1916--)28 1916 ) was an American author regarded as a key transitional figure between literary realism and literary modernism, and is considered by many to be among the greatest novelists in the English language.
  Fact 4.0: Henry James, OM, was an American author.
  Fact 4.1: Henry James was born in 1843.
  Fact 4.2: Henry James died in 1916.
  Fact 4.3: Henry James was regarded as a key transitional figure between literary realism and literary modernism.
  Fact 4.4: Henry James is considered by many to be among the greatest novelists in the English language.
Sentence 5:  He was the son of Henry James, Sr. and the brother of renowned philosopher and psychologist William James and diarist Alice James.
  Fact 5.0: Henry James was the son of Henry James, Sr.
  Fact 5.1: Henry James was the brother of the renowned philosopher and psychologist William James.
  Fact 5.2: Henry James was the brother of diarist Alice James.

Retrieved items:
<item 1>
John Updike
John Hoyer Updike (March 18, 1932 – January 27, 2009) was an American novelist, poet, short story writer, art critic, and literary critic.

 One of only three writers to win the Pulitzer Prize for Fiction more than once (the others were Booth Tarkington and William Faulkner), Updike published more
than twenty novels, more than a dozen short-story collections, as well as poetry, art and literary criticism and children's books during his career.
</item 1>

<item 2>
The Padlock
The Padlock is a two-act 'afterpiece' opera by Charles Dibdin.

 The text was by Isaac Bickerstaffe.

 It debuted in 1768 at the Drury Lane Theatre in London as a companion piece to "The Earl of Warwick".

 It partnered other plays before a run of six performances in tandem with "The Fatal Discovery" by John Home.

 "The Padlock" was a success, largely due to Dibdin's portrayal of Mungo, a blackface caricature of a black servant from the West Indies.

 The company took the production to the United States the next year, where a portrayal by Lewis Hallam, Jr. as Mungo met with even greater accolades.

 The libretto was first published in London in 1768 (?)

 and in Dublin in 1775.

 The play remained in regular circulation in the U.S. as late as 1843.

 It was revived by the Old Vic Company in London and on tour in the UK in 1979 in a new orchestration by Don Fraser and played in a double-bill with Garrick's
"Miss In Her Teens".
</item 2>

<item 3>
The Spectre Knight
The Spectre Knight is a one-act "fanciful operetta" with a libretto by James Albery and music by Alfred Cellier.

 It was first performed on 9 February 1878 at the Opera Comique by the Comedy Opera Company as a companion piece to "The Sorcerer".

 The piece continued to run until 23 March 1878 and was revived by the company from 28 May 1878 to 10 August 1878 as a companion piece to "H.M.S. Pinafore".

 The piece had a run in New York in 1880 and was toured in Britain and America.
</item 3>

<item 4>
What the Butler Saw (play)
What the Butler Saw is a farce written by the English playwright Joe Orton.

 It was premièred at the Queen's Theatre in London on 5 March 1969.

 It was Orton's final play and the second to be performed after his death, following "Funeral Games" in 1968.
</item 4>

<item 5>
James Poe
James Poe (October 4, 1921 – January 24, 1980) was an American film and television screenwriter.

 He is best known for his work on the movies "Around the World in 80 Days" for which he jointly won an Academy Award in 1956, "Cat on a Hot Tin Roof", "Summer
and Smoke", "Lilies of the Field", and "They Shoot Horses, Don't They?

".
</item 5>

<item 6>
Joe Orton
John Kingsley "Joe" Orton (1 January 1933 – 9 August 1967) was an English playwright and author.

 His public career was short but prolific, lasting from 1964 until his death three years later.

 During this brief period he shocked, outraged, and amused audiences with his scandalous black comedies.

 The adjective "Ortonesque" is sometimes used to refer to work characterised by a similarly dark yet farcical cynicism.
</item 6>

<item 7>
Prick Up Your Ears (play)
Prick Up Your Ears is a play by Simon Bent, based on the life of playwright Joe Orton.

 Produced by Sonia Friedman it opened at the Comedy Theatre in London's West End on 30 September 2009 following previews from 17 September.

 It starred Chris New as Joe Orton and Matt Lucas as Orton's lover and murderer, Kenneth Halliwell.
</item 7>

<item 8>
Henry James
Henry James, OM ((1843--)15 1843 – (1916--)28 1916 ) was an American author regarded as a key transitional figure between literary realism and literary
modernism, and is considered by many to be among the greatest novelists in the English language.

 He was the son of Henry James, Sr. and the brother of renowned philosopher and psychologist William James and diarist Alice James.
</item 8>

<item 9>
Entente Cordiale (opera)
Entente Cordiale is a comic opera in one act by Ethel Smyth with an English-language libretto by Smyth, who describes the work as "a post-war comedy in one act
(founded on fact)".

 It was first performed by students at the Royal College of Music in London on 22 July 1925.
</item 9>

<item 10>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 10>

<item 11>
The Ruffian on the Stair
The Ruffian On the Stair is a play by British playwright Joe Orton which was first broadcast on BBC Radio in August 1964.

 It is an unsympathetic yet comedic one-act portrayal of working class England, as played out by a couple and a mysterious young man who toys with their lives.

 It was based on "The Boy Hairdresser", a novel by Orton and his lover Kenneth Halliwell.

 The title and play are based on a few lines from poet and dramatist William Ernest Henley: "Madam Life's a piece in bloom, / Death goes dogging everywhere: /
She's the tenant of the room, / He's the ruffian on the stair."

 "Ruffian" is not as renowned as other works such as "Loot" and "What the Butler Saw", but it is still staged on occasion.
</item 11>

<item 12>
Prick Up Your Ears
Prick Up Your Ears is a 1987 British film, directed by Stephen Frears, about the playwright Joe Orton and his lover Kenneth Halliwell.

 The screenplay was written by Alan Bennett, based on the biography by John Lahr.

 The film stars Gary Oldman as Orton, Alfred Molina as Halliwell, Wallace Shawn as Lahr and Vanessa Redgrave as Peggy Ramsay.
</item 12>

<item 13>
Simon Bent
Simon Bent is a British screenwriter and playwright, notable for work including BBC TV drama "" (2006), the screenplay for the feature film "Christie Malry's
Own Double-Entry" (2000), and the Joe Orton biographical play "Prick Up Your Ears" based on John Lahr's book.
</item 13>

<item 14>
The Henry James Review
The Henry James Review is a triannual peer-reviewed academic journal established in 1979 and is the official publication of the Henry James Society.

 It is dedicated to the scholarly, critical, and theoretical study of the American writer Henry James.

 Each issue focuses on a specific theme of interest and seeks to promote understanding and study of James' contributions.

 The journal is published by the Johns Hopkins University Press and the current editor-in-chief is Susan M. Griffin (University of Louisville).
</item 14>

<item 15>
At the Boar's Head
At the Boar's Head is an opera in one act by the English composer Gustav Holst, his op. 42.

 Holst himself described the work as "A Musical Interlude in One Act".

 The libretto, by the composer himself, is based on Shakespeare's "Henry IV, Part 1" and "Henry IV, Part 2".
</item 15>

<item 16>
Avilion
Avilion is a fantasy novel by British author Robert Holdstock.

 It was published in the United Kingdom on July 16, 2009.

 It is his first Ryhope wood novel since "Gate of Ivory, Gate of Horn" was published in 1997.

 Avilion is Tennyson's term for Avalon in "Idylls of the King".

 Avilion is described by Tennyson as an island valley with ideal weather and fertile land.
</item 16>

<item 17>
A Predicament
"A Predicament" is a humorous short story by Edgar Allan Poe, usually combined with its companion piece "How to Write a Blackwood Article."

 It was originally titled "The Scythe of Time".

 The paired stories parody the Gothic sensation tale, popular in England and America since the early 19th century.
</item 17>

<item 18>
Tatsuhiro Oshiro
Tatsuhiro Ōshiro (大城 立裕 , Ōshiro Tatsuhiro , born 19 September 1925) is a Japanese novelist and playwright.

 He was awarded the Akutagawa Prize in 1967 for his novella of the same year, "The Cocktail Party", which has been adapted for the stage and made into a film.

 Ōshiro has also been an innovator of the traditional Ryukyuan narrative dance form known as kumi odori.

 Having added twenty new pieces to the repertoire, Ōshiro is credited as having "single-handedly revived the genre that originated in the 18th century" by
incorporating Okinawa shibai (dramas in the Okinawan language) and distinctive rhythms to construct a fluid, hybrid cultural identity.

 His writings have been noted for making Okinawan culture and history accessible to Japanese readership, while his more popular works have been critically
praised for "offering an acute perspective on the psychological and moral implications of war and military occupation."
</item 18>

<item 19>
George Orwell
Eric Arthur Blair (25 June 1903 – 21 January 1950), better known by his pen name George Orwell, was an English novelist, essayist, journalist, and critic.

 His work is marked by lucid prose, awareness of social injustice, opposition to totalitarianism, and outspoken support of democratic socialism.
</item 19>

<item 20>
Dorian Gray (disambiguation)
Dorian Gray is the main character of the novel "The Picture of Dorian Gray" (1890) by Oscar Wilde.
</item 20>
=== END ITEM id=a7e4e2f22fc9b17e ===

=== ITEM id=f4658d536dcb9330 ===
Gold sentences and facts:
Sentence 0: The centerpiece of contemporary Thanksgiving in the United States and Canada is a large meal , generally centered on a large roasted turkey . It is served with a variety of side dishes which vary from traditional dishes such as mashed potatoes , stuffing , and cranberry sauce , to ones that reflect regional or cultural heritage . The majority of the dishes in the traditional American version of Thanksgiving dinner are made from foods native to the New World , as according to tradition the Pilgrims received these foods , or learned how to grow them , from the Native Americans . Thanksgiving dinner is the largest eating event in the United States ; people eat more on Thanksgiving than on any other day of the year .
  Fact 0.0: The centerpiece of contemporary Thanksgiving in the United States and Canada is a large meal.
  Fact 0.1: The large meal is generally centered on a large roasted turkey.
  Fact 0.2: The large meal is served with a variety of side dishes.
  Fact 0.3: The side dishes vary from traditional dishes such as mashed potatoes, stuffing, and cranberry sauce.
  Fact 0.4: The side dishes vary to ones that reflect regional or cultural heritage.
  Fact 0.5: The majority of the dishes in the traditional American version of Thanksgiving dinner are made from foods native to the New World.
  Fact 0.6: According to tradition, the Pilgrims received these foods, or learned how to grow them, from the Native Americans.
  Fact 0.7: Thanksgiving dinner is the largest eating event in the United States.
  Fact 0.8: People eat more on Thanksgiving than on any other day of the year.

Retrieved items:
<item 1>
Thanksgiving dinner
Thanksgiving dinner - wikipedia Thanksgiving dinner Jump to : navigation , search ( Almost Traditional ) Thanksgiving Dinner The centerpiece of contemporary
Thanksgiving in the United States and Canada is a large meal , generally centered on a large roasted turkey . It is served with a variety of side dishes which
vary from traditional dishes such as mashed potatoes , stuffing , and cranberry sauce , to ones that reflect regional or cultural heritage . The majority of the
dishes in the traditional American version of Thanksgiving dinner are made from foods native to the New World , as according to tradition the Pilgrims received
these foods , or learned how to grow them , from the Native Americans . Thanksgiving dinner is the largest eating event in the United States ; people eat more
on Thanksgiving than on any other day of the year .
</item 1>

<item 2>
Mayflower
`` Simple Gifts '' `` The Thanksgiving Song '' `` We Gather Together '' `` We Plough the Fields and Scatter '' Associated events Cultural Christmas and holiday
season Harvest festivals Thanksgiving in film Thanksgiving television specials Winter festivals Lighting of the Macy 's Great Tree World 's Largest Disco Black
Friday Parades Novant Health ( Charlotte ) McDonald 's ( Chicago ) America 's ( Detroit ) Oktoberfest ( Kitchener - Waterloo ) Hollywood Christmas ( Los Angeles
) Macy 's ( New York City ) 6abc - Dunkin ' Donuts ( Philadelphia ) Celebrate the Season ( Pittsburgh ) America 's Hometown ( Plymouth ) Protests National Day
of Mourning Unthanksgiving Day Buy Nothing Day Sports Football NFL on Thanksgiving Day CFL Thanksgiving Classic English -- Latin rivalry Missouri Turkey Day
Game Turkey Day Classic Basketball AdvoCare Invitational Battle 4 Atlantis Wooden Legacy Maui Invitational Tournament Turkey Trots Atlanta Marathon Berwick Run
for the Diamonds Buffalo Turkey Trot Dallas Turkey Trot Feaster Five Road Race Manchester Road Race Others National Dog Show Pumpkin chucking Turkey bowling
Turkey Night Grand Prix Retrieved from `` https://en.wikipedia.org/w/index.
</item 2>

<item 3>
Thanksgiving dinner
Copious leftovers are also common following the meal properly . Traditional Thanksgiving foods are sometimes specific to the day of riced potatoes , and
although some of the foods might be seen at any semi-formal meal in the United States , the meal often has something of a ritual or traditional quality . Many
Americans would say it is `` incomplete '' without cranberry sauce , stuffing or dressing , mashed potatoes and gravy , and brussels sprouts . Other commonly
served dishes include winter squash and sweet potatoes , the latter often prepared with sweeteners such as brown sugar , molasses , or marshmallows . Fresh ,
canned , or frozen corn is popular and green beans are frequently served ; in particular , green bean casserole , a product invented in 1955 by the Campbell
Soup Company to promote use of its cream of mushroom soup , has become a Thanksgiving standard . A fresh salad may be included , especially on the West Coast .
Bread rolls or biscuits and cornbread , especially in the South and parts of New England , are served . For dessert , various pies are usually served ,
particularly pumpkin pie , though apple pie , mincemeat pie , sweet potato pie , and pecan pie are often served as well .
</item 3>

<item 4>
Thanksgiving dinner
There are also regional differences as to the stuffing or dressing traditionally served with the turkey . The traditional version has bread cubes , sage , onion
and celery . Southerners generally make their dressing from cornbread , while those in other parts of the country make stuffing from white , wheat or rye bread
as the base . One or several of the following may be added to the dressing / stuffing : oysters , apples , chestnuts , raisins , and sausages or the turkey 's
giblets . Other dishes reflect the region or cultural background of those who have come together for the meal . For example , Sauerkraut ( among those in the
Mid-Atlantic ; especially Baltimore ) is sometimes served . Many African Americans and Southerners serve baked macaroni and cheese and collard greens , along
with chitterlings and sweet potato pie , while some Italian - Americans often have lasagne on the table and Ashkenazi Jews may serve noodle kugel , a sweet
dessert pudding . Other Jewish families may consume foods commonly associated with Hanukkah , such as latkes or a sufganiyah ; the two holidays are usually in
close proximity and on extremely rare occasions overlap .
</item 4>

<item 5>
Thanksgiving dinner
In Alaskan villages , whale meat is sometimes eaten. Irish immigrants have been known to have prime rib of beef as their centerpiece since beef in Ireland was
once a rarity ; families would save up money for this dish to signify newfound prosperity and hope . In the United States , a globalist approach to Thanksgiving
has become common with the impact of immigration . Basic `` Thanksgiving '' ingredients , or the intent of the holiday , can be transformed to a variety of
dishes by using flavors , techniques , and traditions from their own cuisines . Others celebrate the holiday with a variety of dishes particularly when there is
a crowd to be fed , guest 's tastes vary and considering the financial means available . Side dishes ( edit ) A Thanksgiving meal in New England Green bean
casserole Many offerings are typically served alongside the main dish -- so many that , because of the amount of food , the Thanksgiving meal is sometimes
served midday or early afternoon to make time for all the eating , and preparation may begin at dawn or on days prior . Copious leftovers are also common
following the meal properly .
</item 5>

<item 6>
Thanksgiving dinner
The Wild Turkey : Biology and Management . National Wild Turkey Federation . Harrisburg , PA : Stackpole Books . p. 10 . ISBN 978 - 0 - 8117 - 1859 - 2 . Jump
up ^ Corwin , Tom ( February 5 , 2011 ) . `` Super Bowl party food need not send diets crashing '' . The Augusta Chronicle . Augusta , Georgia . Retrieved
February 6 , 2011 . Jump up ^ Bradford , Of Plymouth Plantation 1620 -- 1647 , p. 100 . Jump up ^ Lund , Nicholas ( November 21 , 2013 ) . `` Did Benjamin
Franklin Really Say the National Symbol Should Be the Turkey ? '' . Slate . Archived from the original on 2014 - 04 - 27 . Retrieved November 22 , 2013 . Jump
up ^ Davis , Karen ( 2001 ) . More Than a Meal : The Turkey in History , Myth , Ritual , and Reality . New York : Lantern Books . p. 53 .
</item 6>

<item 7>
Thanksgiving dinner
Most Thanksgiving turkeys are stuffed with a bread - based mixture and roasted . Sage is the traditional herb added to the stuffing , along with chopped celery
, carrots , and onions . Other ingredients , such as chopped chestnuts or other tree nuts , crumbled sausage or bacon , cranberries , raisins , or apples , may
be added to stuffing . If this mixture is prepared outside the bird , it may be known as dressing . Deep - fried turkey is rising in popularity due to its
shorter preparation time , but carries safety risks . The consumption of turkey on Thanksgiving is so ingrained in American culture that each year since 1947 ,
the National Turkey Federation has presented a live turkey to the President of the United States prior to each Thanksgiving . These turkeys were initially
slaughtered and eaten for the President 's Thanksgiving dinner ; since 1989 , the presented turkeys have typically been given a mock pardon to great fanfare and
sent to a park to live out the rest of their usually short natural lives . Alternatives to turkey ( edit ) Non-traditional foods other than turkey are sometimes
served as the main dish for a Thanksgiving dinner . Ham is often served alongside turkey in many non-traditional households .
</item 7>

<item 8>
Thanksgiving dinner
Spirits or cocktails sometimes may be served before the main meal . On the dinner table , unfermented apple cider ( still or sparkling ) or wine are often
served . Pitchers of sweet tea can often be found on Southern tables . Beaujolais nouveau is sometimes served , and the beverage has been marketed as a
Thanksgiving drink since the producers of the wine ( which is made available only for a short window each year ) set the annual release date to be one week
before Thanksgiving beginning in 1985 . See also ( edit ) List of dining events References ( edit ) Wikimedia Commons has media related to Thanksgiving dinner .
Jump up ^ History.com Staff ( 2009 ) , `` History of Thanksgiving '' , History , A + E Networks , archived from the original on January 21 , 2018 , retrieved
November 12 , 2017 Jump up ^ Sifton , Sam ( November 15 , 2016 ) , `` The American Thanksgiving '' , New York Times , retrieved November 12 , 2017 Jump up ^
Dickson , James G. ( 1992 ) . The Wild Turkey : Biology and Management . National Wild Turkey Federation .
</item 8>

<item 9>
Thanksgiving dinner
Alexander Hamilton proclaimed that no `` Citizen of the United States should refrain from turkey on Thanksgiving Day , '' and Benjamin Franklin had high regard
for the wild turkey as an American icon , but turkey was uncommon as Thanksgiving fare until after 1800 . By 1857 , turkey had become part of the traditional
dinner in New England . A Thanksgiving Day dinner served to the Civilian Conservation Corps in 1935 included : pickles , green olives , celery , roast turkey ,
oyster stew , cranberry sauce , giblet gravy , dressing , creamed asparagus tips , snowflake potatoes , baked carrots , hot rolls , fruit salad , mince meat pie
, fruit cake , candies , grapes , apples , clams , fish , and many other food harvests . French drip coffee , cigars and cigarettes . The White House Cook Book
, 1887 , by Mrs. F.L. Gillette , et al.
</item 9>

<item 10>
Thanksgiving dinner
Contents ( hide ) 1 Historical menus 2 Turkey 3 Alternatives to turkey 4 Side dishes 5 Beverages 6 See also 7 References Historical menus ( edit ) 1943
Thanksgiving Day dinner menu from USS Wake Island ( CVE - 65 ) According to what traditionally is known as `` The First Thanksgiving , '' the 1621 feast between
the Pilgrims and the Wampanoag at Plymouth Colony contained waterfowl , venison , ham , lobster , clams , berries , fruit , pumpkin , and squash . William
Bradford noted that , `` besides waterfowl , there was great store of wild turkeys , of which they took many . '' Many of the foods that were included in the
first feast ( except , notably , the seafood ) have since gone on to become staples of the modern Thanksgiving dinner . Early feasts of the Order of Good Cheer
, a French Canadian predecessor to the modern Thanksgiving , featured a potluck dinner with freshly - hunted fowl , game , and fish , hunted and shared by both
French Canadians and local natives . The use of the turkey in the US for Thanksgiving precedes Lincoln 's nationalization of the holiday in 1863 .
</item 10>

<item 11>
Thanksgiving dinner
It is not unheard of for Mexican Americans to serve their turkey with mole and roasted corn . In Puerto Rico , the Thanksgiving meal is completed with arroz con
gandules ( rice with pigeon peas ) or arroz con maiz ( rice with corn ) , pasteles ( root tamales ) stuffed with turkey , pumpkin - coconut crème caramel , corn
bread with longaniza , potato salad , roasted white sweet potatoes and Spanish sparkling hard cider . Turkey in Puerto Rico is stuffed with mofongo . Cuban -
Americans traditionally serve the turkey alongside a small roasted pork and include white rice and black beans or kidney beans . Vegetarians or vegans have been
known to serve alternative entree centerpieces such as a large vegetable pie or a stuffed and baked pumpkin or tofu substitutes . Many Midwesterners ( such as
Minnesotans ) of Norwegian or Scandinavian descent set the table with lefse . Beverages ( edit ) The beverages at Thanksgiving can vary as much as the side
dishes , often depending on who is present at the table and their tastes . Spirits or cocktails sometimes may be served before the main meal .
</item 11>

<item 12>
Thanksgiving dinner
( Pumpkin pie was forbidden because it contained eggs . ) The National Poultry and Egg Board furiously lobbied the President to cease promoting the plan ; it
culminated in a truce at the National Thanksgiving Turkey Presentation shortly before Thanksgiving . Turkey was no longer forbidden , but Eggless Thursdays
remained for the rest of the year , meaning no pumpkin pie was served at the White House dinner that year . Turkey ( edit ) Oven roasted turkey Turkey is the
most common main dish of a Thanksgiving dinner , to the point where Thanksgiving is sometimes colloquially called `` Turkey Day . '' In 2006 , American turkey
growers were expected to raise 270 million turkeys , to be processed into five billion pounds of turkey meat valued at almost $8 billion , with one third of all
turkey consumption occurring in the Thanksgiving - Christmas season , and a per capita consumption of almost 18 pounds ( 8.2 kg ) . The Broad Breasted White
turkey is particularly bred for Thanksgiving dinner and similar large feasts ; its large size ( specimens can grow to over 40 pounds ) and meat content make it
ideal for such situations , although the breed must be artificially bred and suffers from health problems due to its size .
</item 12>

<item 13>
Thanksgiving dinner
McDonald 's ( Chicago ) America 's ( Detroit ) Oktoberfest ( Kitchener - Waterloo ) Hollywood Christmas ( Los Angeles ) Macy 's ( New York City ) 6abc - Dunkin
' Donuts ( Philadelphia ) Celebrate the Season ( Pittsburgh ) America 's Hometown ( Plymouth ) Protests National Day of Mourning Unthanksgiving Day Buy Nothing
Day Sports Football NFL on Thanksgiving Day CFL Thanksgiving Classic English -- Latin rivalry Missouri Turkey Day Game Turkey Day Classic Basketball AdvoCare
Invitational Battle 4 Atlantis Wooden Legacy Maui Invitational Tournament Turkey Trots Atlanta Marathon Berwick Run for the Diamonds Buffalo Turkey Trot Dallas
Turkey Trot Feaster Five Road Race Manchester Road Race Others National Dog Show Pumpkin chucking Turkey bowling Turkey Night Grand Prix Cuisine of the United
States Historical Cuisine of the Thirteen Colonies Thanksgiving dinner Regional List of regional dishes of the United States Allentown , Pennsylvania Appalachia
California Cincinnati Kentucky Hawaii Mid-Atlantic Midwestern Chicago New England New Jersey New Mexico New Orleans New York City Omaha Pacific Northwest
Philadelphia Puerto Rico Southern St.
</item 13>

<item 14>
Thanksgiving dinner
New York Magazine . Retrieved 2010 - 11 - 24 . Jump up ^ Wang , Frances Kai - Hwa ( November 22 , 2009 ) . `` Creating our own multicultural Thanksgiving
traditions '' . AnnArbor.com . Retrieved 2010 - 11 - 24 . Jump up ^ Bo ( November 19 , 2007 ) . `` The Day the Lees discovered Thanksgiving '' . 8Asians.com .
Retrieved 2010 - 11 - 24 . Jump up ^ Scee , Timothy ( October 4 , 2013 ) . Hanukkah Falls on Thanksgiving for the First Time Since 19th Century . Newzjunky.com
. Retrieved October 6 , 2013 . Thanksgiving History and traditions Canada Samuel de Champlain Martin Frobisher Halifax First Nations United States Pilgrims
Mayflower Plymouth Colony Plymouth ,
</item 14>

<item 15>
Thanksgiving dinner
Louis Cajun Creole Lowcountry Texas Barbecue in Texas Tex - Mex Floribbean Southwest Western Ethnic American Chinese Greek American Soul food Native American
Pennsylvania Dutch Asian Indian American Italian American Tlingit List articles American foods American breads American cheeses American desserts American
regional and fusion cuisines American sandwiches Foods of the Southern United States Soul foods and dishes Miscellaneous Barbecue Christmas food Fast food
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Thanksgiving_dinner&oldid=832688262 '' Categories : American cuisine Canadian cuisine Thanksgiving
Thanksgiving food Dinner Dining events Hidden categories : Use mdy dates from February 2013 All articles with unsourced statements Articles with unsourced
statements from November 2015 Articles with unsourced statements from November 2009 Commons category with page title different than on Wikidata Talk Contents
About Wikipedia Afrikaans Español Français Bahasa Indonesia Bahasa Melayu 中文 Edit links This page was last edited on 27 March 2018 , at 13 : 02 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy .
</item 15>

<item 16>
Thanksgiving dinner
The New York Times . Retrieved November 17 , 2017 . Jump up ^ Briggs , Mike ( July 17 , 2006 ) . `` Regional Farm Bill field hearing : Cape Girardeau , MO '' .
U.S. Senate Committee on Agriculture , Nutrition & Forestry . Jump up ^ Hart , Jay ( 2012 - 11 - 21 ) . `` Boom ! Catching up with John Madden to talk all
things ... turducken Shutdown Corner -- Yahoo Sports Canada '' . Ca.sports.yahoo.com . Retrieved 2014 - 02 - 13 . Jump up ^ D'Oro , Rachel ( November 17 , 2006
) . `` Alaskan Thanksgiving Feast : Whale Meat '' . Associated Press . Archived from the original on January 28 , 2018 . Retrieved January 28 , 2018 . Jump up ^
Duffy , Gillian ( November 4 , 2007 ) . `` The Globalist 's Thanksgiving '' . New York Magazine . Retrieved 2010 - 11 - 24 .
</item 16>

<item 17>
Thanksgiving dinner
F.L. Gillette , et al. , had the following menu : oysters on half shell , cream of chicken soup , fried smelts , sauce tartare , roast turkey , cranberry sauce
, mashed potatoes , baked squash , boiled onions , parsnip fritters , olives , chicken salad , venison pastry , pumpkin pie , mince pie , Charlotte russe ,
almond ice cream , lemon jelly , hickory nut cake , cheese , fruits and coffee . Sugar , among other food commodities , was rationed from 1942 to 1946 . In 1947
, as part of a voluntary rationing campaign , the Harry Truman Administration attempted to promote `` Poultryless Thursdays , '' discouraging Americans from
eating poultry or egg products on Thursdays . Because Thanksgiving is always on a Thursday , this meant that turkey and pumpkin pie , two Thanksgiving staples ,
were forbidden , not only for that holiday , but for Christmas and New Year 's Day as well , since those holidays landed on Thursday in 1947 . ( Pumpkin pie was
forbidden because it contained eggs . )
</item 17>

<item 18>
Thanksgiving dinner
Massachusetts Plymouth Rock Native Americans Samoset Squanto Wampanoag Cornucopia National Thanksgiving Proclamation Franksgiving National Thanksgiving Turkey
Presentation William Penn Sarah Josepha Hale Blackout Wednesday Abraham Lincoln Mourt 's Relation Cuisine Thanksgiving dinner Turkey Deep - fried Tofurkey
Stuffing Gravy Butternut squash Apple cider Hazelnuts Cranberry sauce Carrots Mashed potatoes Sweet potatoes Acorn squash Yams Corn Green bean casserole Apple
pie Pumpkin pie Pecan pie Sweet potato pie Tamale Songs `` Alice 's Restaurant '' `` Bless This House '' `` Bringing In the Sheaves '' `` Come , Ye Thankful
People , Come '' `` For the Beauty of the Earth '' `` Jingle Bells '' `` Let All Things Now Living '' `` Now Thank We All Our God '' `` Over the River and
Through the Wood '' `` Simple Gifts '' `` The Thanksgiving Song '' `` We Gather Together '' `` We Plough the Fields and Scatter '' Associated events Cultural
Christmas and holiday season Harvest festivals Thanksgiving in film Thanksgiving television specials Winter festivals Lighting of the Macy 's Great Tree World
's Largest Disco Black Friday Parades Novant Health ( Charlotte ) McDonald 's ( Chicago ) America 's ( Detroit ) Oktoberfest ( Kitchener - Waterloo
</item 18>

<item 19>
Mayflower
and Little James passengers Plymouth Rock The Mayflower Society Mayflower House Museum Pilgrim Hall Museum Mayflower II Harwich Mayflower Project National
Monument to the Forefathers Pilgrim Monument Thanksgiving History and traditions Canada Samuel de Champlain Martin Frobisher Halifax First Nations United States
Pilgrims Mayflower Plymouth Colony Plymouth , Massachusetts Plymouth Rock Native Americans Samoset Squanto Wampanoag Cornucopia National Thanksgiving
Proclamation Franksgiving National Thanksgiving Turkey Presentation William Penn Sarah Josepha Hale Blackout Wednesday Abraham Lincoln Mourt 's Relation Cuisine
Thanksgiving dinner Turkey Deep - fried Tofurkey Stuffing Gravy Butternut squash Apple cider Hazelnuts Cranberry sauce Carrots Mashed potatoes Sweet potatoes
Acorn squash Yams Corn Green bean casserole Apple pie Pumpkin pie Pecan pie Sweet potato pie Tamale Songs `` Alice 's Restaurant '' `` Bless This House '' ``
Bringing In the Sheaves '' `` Come , Ye Thankful People , Come '' `` For the Beauty of the Earth '' `` Jingle Bells '' `` Let All Things Now Living '' `` Now
Thank We All Our God '' `` Over the River and Through the Wood '' `` Simple Gifts '' `` The Thanksgiving Song '' `` We Gather Together '' `` We Plough the
Fields
</item 19>

<item 20>
Thanksgiving dinner
Ham is often served alongside turkey in many non-traditional households . Goose and duck , foods which were traditional European centerpieces of Christmas
dinners before being displaced , are now sometimes served in place of the Thanksgiving turkey . Sometimes , fowl native to the region where the meal is taking
place is used ; for example , an article in Texas Monthly magazine suggested quail as the main dish for a Texan Thanksgiving feast . John Madden , who appeared
on television for the NFL Thanksgiving Day game from 1981 to 2001 , frequently advocated his fondness for the turducken , deboned turkey , duck and chicken
nested inside each other then cooked . In a few areas of the West Coast of the United States , Dungeness crab is common as an alternate main dish , as crab
season starts in early November . Similarly , Thanksgiving falls within deer hunting season in the Northeastern United States , which encourages the use of
venison as a centerpiece . Vegetarians or vegans may have a tofu , wheat gluten or lentil - based substitute ; or stuffed squash . In Alaskan villages , whale
meat is sometimes eaten.
</item 20>
=== END ITEM id=f4658d536dcb9330 ===
