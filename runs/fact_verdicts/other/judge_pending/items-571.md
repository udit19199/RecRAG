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

=== ITEM id=de3920d365a1436a ===
Gold sentences and facts:
Sentence 0: Homer Jay Simpson is a fictional character and the main protagonist of the American animated television series "The Simpsons" as the patriarch of the eponymous family.
  Fact 0.0: Homer Jay Simpson is a fictional character.
  Fact 0.1: Homer Jay Simpson is the main protagonist of the American animated television series 'The Simpsons'.
  Fact 0.2: Homer Jay Simpson is the patriarch of the Simpson family, the family the show is named after.
Sentence 1:  He is voiced by Dan Castellaneta and first appeared on television, along with the rest of his family, in "The Tracey Ullman Show" short "Good Night" on April 19, 1987.
  Fact 1.0: Homer Simpson is voiced by Dan Castellaneta.
  Fact 1.1: Homer Simpson first appeared on television along with the rest of his family.
  Fact 1.2: Homer Simpson's first television appearance was in the short 'Good Night' from 'The Tracey Ullman Show'.
  Fact 1.3: Homer Simpson's first television appearance was on April 19, 1987.
Sentence 2: Daniel Louis Castellaneta ( ; born October 29, 1957) is an American actor, voice actor, comedian and screenwriter.
  Fact 2.0: Daniel Louis Castellaneta was born October 29, 1957.
  Fact 2.1: Daniel Louis Castellaneta is an American actor.
  Fact 2.2: Daniel Louis Castellaneta is a voice actor.
  Fact 2.3: Daniel Louis Castellaneta is a comedian.
  Fact 2.4: Daniel Louis Castellaneta is a screenwriter.

Retrieved items:
<item 1>
Citizen Joe
"Citizen Joe" is the fifteenth episode for season eight of the Canadian-American military science fiction television series "Stargate SG-1".

 The episode features known voice actor Dan Castellaneta, who voices Homer Simpson in "The Simpsons".

 The episode was written by executive producer Robert C. Cooper, the episode was directed by Andy Mikita.

 The episode received a below average Nielsen household rating and received no syndication rating to compare.

 The episode got strong reviews from major media publishers worldwide.
</item 1>

<item 2>
Rodger Bumpass
Rodger Bumpass (born November 20, 1951) is an American actor and voice actor.

 He is best known for his long-running role as Squidward Tentacles on the American animated television series "SpongeBob SquarePants".

 He voices many other characters on the show, including Dr. Forrest and various anchovies.

 He also voiced The Chief in the animated series "Where on Earth Is Carmen Sandiego?

", and Mr. Besser, the school principal in the animated series "The Kids from Room 402".

 Bumpass has many other credits in animated films, animated television series, and video games.
</item 2>

<item 3>
Mona Leaves-a
"Mona Leaves-a" is the nineteenth episode of "The Simpsons"<nowiki>'</nowiki> nineteenth season.

 It originally aired on the Fox network in the United States on May 11, 2008.

 The episode features the death of Homer's mother, Mona Simpson.

 Homer is reunited with his mother, Mona, but is not willing to forgive her for all the times she left him as a child.

 When she dies, a guilt-ridden Homer attempts to make it up to her by fulfilling her final wishes.

 It was written by Joel H. Cohen and directed by Mike B. Anderson and Ralph Sosa.

 Glenn Close makes her third appearance as Mona Simpson, and Lance Armstrong has a cameo as himself.
</item 3>

<item 4>
Mona Simpson (The Simpsons)
Mona Penelope Simpson (née Olsen) is a recurring fictional character in the animated television series "The Simpsons".

 She has been voiced by several actresses, including Maggie Roswell, Tress MacNeille, Pamela Hayden, and most prominently, Glenn Close.

 Glenn Close's performances as Mona have been well received by critics and she was named one of the top 25 guest stars on the show by IGN.
</item 4>

<item 5>
Homer to the Max
"Homer to the Max" is the thirteenth episode of "The Simpsons"<nowiki>'</nowiki> tenth season.

 It originally aired on the Fox network in the United States on February 7, 1999.

 In the episode, Homer discovers that a new television show, "Police Cops", has a hero also named Homer Simpson.

 He is delighted with the positive attention he receives because of his name, but when the television character is rewritten from a hero to a bumbling idiot, he
is mocked and taunted, so he changes his name to "Max Power" to rid himself of the negative attention.

 Max gains new friends, and is forced into a protest to prevent a forest from being knocked down.

 In the end, he changes his name back to Homer Simpson.
</item 5>

<item 6>
Flaming Moe's
"Flaming Moe's" is the tenth episode of "The Simpsons"' third season.

 It first aired on the Fox network in the United States on November 21, 1991.

 In the episode, Homer tells Moe Szyslak of a secret alcoholic cocktail that includes cough medicine and fire that he calls "Flaming Homer".

 Moe steals the recipe from Homer, renames the drink the "Flaming Moe" and begins selling it at his tavern.

 The drink is a success and boosts business and patronage, but Homer is angry at Moe for his betrayal, and seeks revenge.
</item 6>

<item 7>
List of The Simpsons comics
The following is a list of comic book series based on the animated TV show The Simpsons and published by Bongo Comics in the United States.

 The first comic strips based on "The Simpsons" appeared in 1991 in the magazine "Simpsons Illustrated" (not to be confused with the comic publications from
2012 bearing the same name), which was a companion magazine to the show.

 The comic strips were popular and a one-shot comic book entitled "Simpsons Comics and Stories", containing three different stories, was released in 1993 for
the fans.

 The book was a success and due to this, the creator of "The Simpsons", Matt Groening, and his companions Bill Morrison, Mike Rote, Steve Vance and Cindy Vance
created the publishing company Bongo Comics.

 By the end of 1993, Bongo was publishing four titles: "Simpsons Comics", "Bartman", "Radioactive Man" and "Itchy & Scratchy Comics".
</item 7>

<item 8>
Homer Simpson, This Is Your Wife
"Homer Simpson, This Is Your Wife" is the fifteenth episode of the seventeenth season of the American animated television sitcom "The Simpsons".

 It originally aired on the Fox network in the United States on March 26, 2006, and was watched by around ten million people during that broadcast.

 In the episode, Homer signs the Simpson family up for a reality show in which the mothers of two families switch places.

 Marge gets to live with a friendly man named Charles and his perfect son, while Homer, Bart, and Lisa must spend time with Charles' strict wife Verity.
</item 8>

<item 9>
Ned Flanders
Nedward "Ned" Flanders, Jr. is a recurring fictional character in the animated television series "The Simpsons".

 He is voiced by Harry Shearer, and first appeared in the series premiere episode "Simpsons Roasting on an Open Fire".

 He is the good-natured, cheery next-door neighbor to the Simpson family and is generally loathed by Homer Simpson.

 A devout Evangelical Christian with an annoyingly perfect family, he is among the friendliest and most compassionate of Springfield's residents and is
generally considered a pillar of the Springfield community.
</item 9>

<item 10>
Moho House
"Moho House" is the twenty first episode of the twenty-eighth season of the animated television series "The Simpsons", and the 617th episode of the series
overall.

 It aired in the United States on Fox on May 7, 2017.
</item 10>

<item 11>
Homer Simpson
Homer Jay Simpson is a fictional character and the main protagonist of the American animated television series "The Simpsons" as the patriarch of the eponymous
family.

 He is voiced by Dan Castellaneta and first appeared on television, along with the rest of his family, in "The Tracey Ullman Show" short "Good Night" on April
19, 1987.

 Homer was created and designed by cartoonist Matt Groening while he was waiting in the lobby of James L. Brooks' office.

 Groening had been called to pitch a series of shorts based on his comic strip "Life in Hell" but instead decided to create a new set of characters.

 He named the character after his father, Homer Groening.

 After appearing for three seasons on "The Tracey Ullman Show", the Simpson family got their own series on Fox that debuted December 17, 1989.
</item 11>

<item 12>
The Simpsons Theme
"The Simpsons" Theme", also referred to as "The Simpsons" Main Title Theme" in album releases, is the theme music of the animated television series "The
Simpsons".

 It plays during the opening sequence and was composed by Danny Elfman in 1989, after series creator Matt Groening approached him requesting a retro-style
theme.

 The piece, which took 3 days, 2 hours, 48 minutes, and 19 seconds to create, has been noted by Elfman as the most popular of his career.

 The theme, as used for the opening sequence, was re-arranged during season 2, and the current arrangement by Alf Clausen was introduced at the beginning of the
third season.
</item 12>

<item 13>
The Itchy &amp; Scratchy Show
(voiced by Alex Rocco, and, later, Hank Azaria), who runs the studio and produces the show.
</item 13>

<item 14>
The Simpsons (season 28)
The twenty-eighth season of the animated television series "The Simpsons" began airing on Fox in the United States on September 25, 2016, and ended on May 21,
2017.

 On May 4, 2015, Fox announced that "The Simpsons" had been renewed for season 28.
</item 14>

<item 15>
The Itchy &amp; Scratchy Show
The Itchy & Scratchy Show (often shortened as Itchy & Scratchy) is a running gag and fictional animated television series featured in the American animated
television series "The Simpsons".

 It usually appears as a part of "The Krusty the Clown Show", watched regularly by Bart Simpson and Lisa Simpson.

 Itself an animated cartoon, "The Itchy & Scratchy Show" depicts a sadistic anthropomorphic blue mouse, Itchy (voiced by Dan Castellaneta), who repeatedly maims
and kills an anthropomorphic, hapless threadbare black cat, Scratchy (voiced by Harry Shearer).

 The cartoon first appeared in "The Tracey Ullman Show" short "The Bart Simpson Show", which originally aired November 20, 1988.

 The cartoon's first appearance in "The Simpsons" was in the 1990 episode "There's No Disgrace Like Home".

 Typically presented as 15-to-60-second-long cartoons, the show is filled with gratuitous violence.

 "The Simpsons" also occasionally features characters who are involved with the production of "The Itchy & Scratchy Show", including Roger Meyers Jr.
</item 15>

<item 16>
Girly Edition
"Girly Edition" is the twenty-first episode in the ninth season of the American animated television series "The Simpsons".

 It originally aired on the Fox network in the United States on April 19, 1998.

 In the episode, Lisa and Bart Simpson must co-anchor a new news program, though when Bart is seen as a more successful news anchor, Lisa becomes jealous and
seeks revenge.

 Meanwhile, in the subplot, Homer Simpson gets a monkey helper because of his laziness.

 "Girly Edition" was the first episode written by Larry Doyle and was directed by Mark Kirkland.

 Much of the subplot was inspired by the film "Monkey Shines".

 Critics gave the episode positive reviews and it was well received by Lisa's voice actress Yeardley Smith.
</item 16>

<item 17>
Dan Castellaneta
Daniel Louis Castellaneta ( ; born October 29, 1957) is an American actor, voice actor, comedian and screenwriter.

 Noted for his long-running role as Homer Simpson on the animated television series "The Simpsons", he also voices many other characters for the show, including
Abraham "Grampa" Simpson, Barney Gumble, Krusty the Clown, Sideshow Mel, Groundskeeper Willie, Mayor Quimby and Hans Moleman.
</item 17>

<item 18>
Grampa Simpson
Abraham Jedediah Simpson II, often known as Grampa, is a fictional character in the animated television series "The Simpsons".

 He made his first appearance in the episode entitled "Grampa and the Kids", a Simpsons short on "The Tracey Ullman Show".

 Voiced by Dan Castellaneta, he is the father of Homer Simpson and the grandfather of Bart, Lisa and Maggie Simpson.

 In the 1000th issue of "Entertainment Weekly", Grampa was selected as the Grandpa for "The Perfect TV Family".
</item 18>

<item 19>
Good Night (The Simpsons short)
"Good Night" (also known as "Good Night Simpsons") is the first of forty-eight Simpsons shorts that appeared on the variety show "The Tracey Ullman Show".

 It originally aired on the Fox network in the United States on April 19, 1987, during the third episode of "The Tracey Ullman Show" and marks the first
appearance of the Simpson family — Homer, Marge, Bart, Lisa, and Maggie — on television.

 After three seasons on Tracey Ullman, the shorts would be adapted into the animated show "The Simpsons".

 "Good Night" has since been aired on the show in the episode "The Simpsons 138th Episode Spectacular" (in its entirety), along with several other Ullman
shorts, and is one of the few shorts to ever be released on DVD, being included in the Season 1 DVD set.
</item 19>

<item 20>
Moe Szyslak
Morris "Moe" Szyslak is a fictional character from the American animated television series "The Simpsons".

 He is voiced by Hank Azaria and first appeared in the series premiere episode "Simpsons Roasting on an Open Fire".

 Moe is the proprietor and bartender of Moe's Tavern, a Springfield bar frequented by Homer Simpson, Barney Gumble, Carl Carlson, Lenny Leonard, Sam, Larry, and
others.
</item 20>
=== END ITEM id=de3920d365a1436a ===

=== ITEM id=b62abbdf328eba6c ===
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
Krysten Ritter
Ritter told Philadelphia Style that she felt her `` outgoing and bubbly and funny '' personality as a performer helped her transition into acting naturally by
letting her entertain the casting people . She won several bit film roles starting in 2001 , and then played a 1950s art history student in Julia Roberts ' Mona
Lisa Smile ( 2003 ) . In 2006 , she appeared in All This Intimacy , a two - act , Off - Broadway play by Rajiv Joseph , at the Second Stage Theatre . Ritter
signed on to star in the premiere of Zach Braff 's play , All New People , at Second Stage Theatre . Anna Camp , David Wilson Barnes and Justin Bartha
co-starred in the production under the direction of Peter DuBois . Ritter had a number of guest starring roles on television , and appeared on the second season
of Veronica Mars , playing Gia Goodman , the daughter of mayor Woody Goodman ( Steve Guttenberg ) . Ritter guest - starred on Gilmore Girls for eight episodes
from 2006 to 2007 as Rory Gilmore 's friend , Lucy .
</item 1>

<item 2>
Krysten Ritter
The The Last International Playboy Ozzy 2008 27 Dresses Gina the goth 2008 What Happens in Vegas Kelly 2009 Glock Beretta Short film 2009 Confessions of a
Shopaholic Suze Cleath - Stuart She 's Out of My League Patty How to Make Love to a Woman Lauren 2011 Killing Bono Gloria 2011 Life Happens Kim Also writer and
co-producer 2011 Margaret Shopgirl 2012 BuzzKill Nicole 2012 Vamps Stacy Daimen 2012 Refuge Amy 2014 Listen Up Philip Melanie 2014 Veronica Mars Gia Goodman
2014 Asthma Ruby 2014 Search Party Christy 2014 Big Eyes DeAnn 2017 Hero , The The Hero Lucy Television ( edit ) Year Title Role Notes Whoopi Brynn Episode : ``
The Squatters '' One Life to Live Kay 4 episodes Law & Order Tracy Warren Episode : `` Everybody Loves Raimondo 's '' Tanner on Tanner Saleswoman 2 episodes
2005 Jonny Zero Quinn Episode : `` Pilot '' 2005 -- 2006 Veronica Mars Gia Goodman Recurring role ; 8 episodes 2006 Bedford Diaries ,
</item 2>

<item 3>
Slasher (TV series)
Mark Ghanimé as Justin Faysal , who with husband Robin purchased several properties in Waterbury , including the storefront location that serves as Sarah 's art
gallery . Dylan Taylor as Bryan Ingram , Sarah 's father Alysa King as Rachel Ingram , Sarah 's mother Victoria Snow as Sonja Edwards , Brenda 's former
childhood friend and her intended victim in a prom night 1968 incident . Hannah Endicott - Douglas as Ariel Peterson , Heather 's missing daughter Shawn Ahmed
as Sharma , an officer in Waterbury 's police force Booth Savage as Ronald Edwards , the Mayor of Waterbury Susannah Hoffman as Marjorie Travers , a prostitute
and drug addict Season 2 : Guilty Party ( edit ) Leslie Hope as Judith Berry Lovell Adams - Gray as Peter Broome Jim Watson as Noah Jenkins Christopher Jacot as
Antoine Paulino Nunes as Mark Rankin Ty Olsson as Glenn Morgan / Benny Ironside : A former prisoner , and the sixth to die in the present . A year ago , Benny
was serving time in prison when he met a new inmate with whom he entered into a romantic relationship .
</item 3>

<item 4>
High School Musical 2
Taylor McKessie ( Monique Coleman ) is Gabriella 's best friend . She is also friends with Kelsi Nielsen and Martha Cox and is dating Chad . She is captain of
the school Scholastic Decathlon team . She has a summer job at Lava Springs as an Activities Coordinator . Thomas Fulton ( Mark L. Taylor ) is the manager of
Lava Springs . Coach Jack Bolton ( Bart Johnson ) is Troy 's father and East High 's basketball coach . Darby Evans ( Jessica Tuck ) is Sharpay and Ryan 's
mother and president of the Lava Springs Board . Vance Evans ( Robert Curtis Brown ) is Sharpay and Ryan 's father . Ms. Darbus ( Alyson Reed ) is the stern
drama teacher at East High . Zeke Baylor ( Chris Warren Jr . ) is friends with Troy and Chad and plays for the basketball team . Jason Cross ( Ryne Sanborn ) is
friends with Troy , Chad , and Zeke and plays on the basketball team . Kelsi Nielsen ( Olesya Rulin ) is friends with Gabriella and Taylor and a pianist and
composer .
</item 4>

<item 5>
When Calls the Heart
2018 ( 2018 - 04 - 22 ) Cast ( edit ) Main ( edit ) Erin Krakow as Elizabeth Thatcher Thornton Daniel Lissing as Jack Thornton ( Seasons 1 - 5 ) Lori Loughlin
as Abigail Stanton Jack Wagner as Bill Avery Martin Cummins as Henry Gowen Pascale Hutton as Rosemary LeVeaux Coulter Kavan Smith as Leland Coulter Recurring (
edit ) Paul Greene as Carson Shepherd Gracyn Shinyei as Emily Montgomery Loretta Walsh as Florence Blakeley Erica Carroll as Dottie Ramsey Mark Humphrey as
Frank Hogan Johannah Newmarch as Molly Sullivan Mitchell Kummen as Gabe Montgomery Logan Williams as Miles Montgomery Ben Rosenbaum as Hickam Carter Ryan
Evancic as Cody Hastings Chelah Horsdal as Cat Montgomery Steve Bacic as Charles Spurlock Kristina Wagner as Nora Avery Aren Buchholz as Jesse Flynn Charlotte
Hegele as Julie Thatcher Andrea Brooks as Faith Carter Eva Bourne as Clara Stanton Ava Grace Cooper as Opal Max Lloyd - Jones as Tom Thornton Brooke Shields as
Charlotte Thornton Devon Weigel as Viola Thatcher Marcus Rosner as Charles Kensington Mamie Laverock as Rosaleen Sullivan Adrian Hough as Reverend
</item 5>

<item 6>
Daren Kagasoff
Daren Kagasoff - wikipedia Daren Kagasoff Jump to : navigation , search Daren Kagasoff At the Twilight premiere Daren Maxwell Kagasoff ( 1987 - 09 - 16 )
September 16 , 1987 ( age 30 ) Encino , California , U.S. Occupation Actor Years active 2008 -- present Daren Maxwell Kagasoff ( KA - guh - sawf ) ( born
September 16 , 1987 ) is an American actor . He is known for starring as Ricky Underwood on the ABC Family teen drama series The Secret Life of the American
Teenager from 2008 to 2013 . Contents ( hide ) 1 Early life 2 Career 3 Filmography 4 Awards and nominations 5 References 6 External links Early Life ( edit )
Kagasoff was born in Encino , California to Elise Kagasoff ( née Levy ) and Barry Kagasoff , a diamond merchant . He is the middle of three children ; he has an
older brother , Justin , and a younger sister , Natalie .
</item 6>

<item 7>
Anne (TV series)
The Return Bill Nye Saves the World Dear White People Cable Girls Spirit Riding Free Anne with an E El Chapo Free Rein GLOW Castlevania Friends from College
Ozark The Worst Witch Atypical True and the Rainbow Kingdom Greenhouse Academy The Confession Tapes American Vandal Neo Yokio Jack Whitehall : Travels with My
Father Big Mouth The Magic School Bus Rides Again Suburra Mindhunter Super Monsters Cuando conocí al Chapo : La historia de Kate del Castillo Beyond Stranger
Things Blazing Transfer Student The Punisher Shot in the Dark Stretch Armstrong and the Flex Fighters She 's Gotta Have It Dark Wormwood The Toys That Made Us
Since 2018 The End of the F * * * ing World My Next Guest Needs No Introduction with David Letterman Trolls : The Beat Goes On ! Llama Llama The New Legends of
Monkey Altered Carbon Dirty Money Queer Eye First Team : Juventus The Joel McHale Show with Joel McHale Ugly Delicious B : The Beginning Flint Town Girls
Incarcerated A.I.C.O. - Incarnation - Nailed It !
</item 7>

<item 8>
Josh Stewart
William LaMontagne Jr . Recurring role , 11 episodes 2008 Raising the Bar Dan Denton Episode : `` Hang Time '' ER Daniel Episode : `` Under Pressure '' 2009 CSI
: Miami Colin Astor Episode : `` Smoke Gets in Your CSI 's '' Southland Vid Holmes Episode : `` Unknown Trouble '' The Mentalist Harlan McAdoo Episode : `` The
Scarlett Letter '' Ghost Whisperer Robert Wharton Episode : `` Living Nightmare '' 2010 -- 11 No Ordinary Family Joshua Recurring role , 14 episodes 2012 Grimm
Bill Episode : `` The Bottle Imp '' The Walking Dead : Cold Storage Chase Web series , 4 episodes 2016 Lewis and Clark Reuben Field Pre-production , television
miniseries 2017 - present Shooter Solotov Recurring role References ( edit ) Jump up ^ `` Josh Stewart : Credit Listings '' . TV.com . Archived from the
original on December 2 , 2009 . Retrieved May 27 , 2009 . ^ Jump up to : `` Josh Stewart Featured Star on New FX Show Dirt '' . WVWC.edu . January 11 , 2007 .
</item 8>

<item 9>
Krysten Ritter
She also played the first iteration of Allison Stark on the Fox sitcom ' Til Death ( which eventually had four actresses play that role through its run ) .
Ritter at the premiere of 27 Dresses in January 2008 Ritter continued working in film , often cast as the best friend of the lead character . In 2008 , she had
supporting roles in the romantic comedies What Happens in Vegas and 27 Dresses . She co-starred in the 2009 film Confessions of a Shopaholic as Suze , the best
friend of Isla Fisher 's character . Ritter spent three months shooting She 's Out of My League in Pittsburgh in 2008 . She played Patty , the cynical best
friend of Alice Eve 's character Molly . Ritter was cast as a young Carol Rhodes in an episode of The CW 's teen drama series Gossip Girl titled `` Valley Girls
'' , which aired May 11 , 2009 . The episode was a backdoor pilot for a proposed spin - off series of the same title , set in 1980s Los Angeles , that would
chronicle the teenage years of the character Lily van der Woodsen .
</item 9>

<item 10>
Krysten Ritter
Ritter described her character Carol , Lily 's sister , as `` the outcast '' , and `` an ' 80s Sunset Strip rocker '' to Access Hollywood . The series was not
picked up by the network for the 2009 -- 10 season . Ritter co-starred as Jane Margolis on the second season of AMC 's drama series Breaking Bad , and starred
in the film How to Make Love to a Woman ( 2009 ) , based on a best - selling book by adult film star Jenna Jameson . She also co-starred with Jason Behr in the
independent film The Last International Playboy ( 2009 ) , as Ozzy , a drug addict . Ritter sold a television pilot that she wrote based on her experiences as a
model , named Model Camp . She appeared in the comedy web series Woke Up Dead in 2009 , playing Cassie alongside Jon Heder as Drex . In 2010 , Ritter starred in
the television series Gravity alongside Ivan Sergei , Ving Rhames , and Rachel Hunter , playing the sharp and quirky Lily . The Starz comedy - drama centers on
a group of out - patient suicide survivors .
</item 10>

<item 11>
Krysten Ritter
8 episodes 2006 Bedford Diaries , The The Bedford Diaries Erin Kavenaugh 2 episodes 2006 -- 2007 Gilmore Girls Lucy Recurring role ; 8 episodes 2006 -- 2007 '
Til Death Allison Stark 5 episodes 2006 Justice Eva Episode : `` Christmas Party '' 2007 Big Day Ellen Episode : `` The Ceremony '' 2009 -- 2010 Breaking Bad
Jane Margolis Recurring role ; 9 episodes 2009 Gossip Girl Young Carol Rhodes Episode : `` Valley Girls '' Gravity Lily Champagne Main role ; 10 episodes 2011
Love Bites Cassie Episode : `` Firsts '' 2012 -- 2013 Do n't Trust the B -- -- in Apartment 23 Chloe Lead role ; 26 episodes 2013 Robot Chicken Dana Polk (
voice ) Episode : `` Immortal '' 2013 Cleveland Show , The The Cleveland Show Gina ( voice ) Episode : `` California Dreamin ' ( All the Cleves Are Brown ) ''
2013 Eric Andre Show , The The Eric Andre Show Herself Episode : `` Krysten Ritter ; Dominic Monaghan '' 2014 Blacklist ,
</item 11>

<item 12>
Stranger Things
Joe Davison as a technician at Hawkins Laboratory . Priah Ferguson as Erica Sinclair , Lucas ' younger sister . Guest Introduced in season one Ross Partridge as
Lonnie Byers , the drunk , egotistical , selfish ex-husband of Joyce Byers and father of Jonathan and Will . He has a much younger girlfriend named Cynthia .
Chris Sullivan as Benny Hammond , owner and chef of Benny 's Burgers , and friend of Hopper . Andrew Benator as a scientist at Hawkins Laboratory . Glennellen
Anderson as Nicole , a classmate of Nancy , Steve and Jonathan . Pete Burris as the head of security at Hawkins Laboratory . Jerri Tubbs as Diane Hopper , Jim
's ex-wife . Amy Seimetz as Becky Ives , Terry 's sister who takes care of her . Elle Graham as Sarah Hopper , Jim and Diane 's daughter . Executive producer
Shawn Levy cameos as a morgue worker . Introduced in season two Kai L. Greene as Funshine , a member of Kali 's crew . James Landry Hébert as Axel , a member of
Kali 's crew .
</item 12>

<item 13>
Daren Kagasoff
The film was released in October 2014 . In September 2014 , Kagasoff joined the cast of the Red Band Society , a comedy - drama series on Fox for the 2014 -- 15
American television season developed by Margaret Nagle . He had a recurring role playing Kara 's love interest , Hunter Cole . The series premiered on September
17 , 2014 and was canceled after one season . Filmography ( edit ) Television and film roles Year Title Role Notes 2008 -- 2013 Secret Life of the American
Teenager , The The Secret Life of the American Teenager Richard `` Ricky '' Underwood Main role 2014 Ouija Trevor Film 2014 Blue Daren Web series ; 2 episodes
2014 Delirium Alex Sheathes Unsold television pilot ( FOX ) 2014 Stalker Eric Bates Episode : Pilot 2014 -- 2015 Red Band Society Hunter Cole Recurring role , 7
episodes 2015 Paradise Pictures Wyatt Osborne Unsold television pilot ( USA ) 2017 S.W.A.T.
</item 13>

<item 14>
Josh Stewart
Draper 2009 The Collector Arkin Law Abiding Citizen Rupert Ames Beneath the Dark Paul 2012 The Dark Knight Rises Barsad The Collection Arkin 2013 Event 15
Sergeant Oldsman The Hunted Jake 2014 Transcendence Paul Interstellar CASE ( voice ) 2016 The Finest Hours Tchuda Southerland Discarnate Casey Blackburn
Post-production Cold Moon Nathan Redfield Post-production The Neighbor 2018 Insidious : The Last Key Gerald Rainier Television Year Film Role Notes 2000 Dawson
's Creek Extra Episode : `` To Green , With Love '' 2003 Then Came Jones Bill Jenkins Pilot , not picked up CSI Sean Cleary Episode : `` Bad to the Bone 2004 --
05 Third Watch Officer Brendan Finney Main role ( season 6 ) , 20 episodes 2007 -- 08 Dirt Holt McLaren Main role , 20 episodes 2007 -- present Criminal Minds
Det . William LaMontagne Jr .
</item 14>

<item 15>
Daren Kagasoff
Gordon Episode : `` Imposters '' Awards and nominations ( edit ) Year Award Work Result 2009 Teen Choice Award Choice TV Breakout Star : Male The Secret Life of
the American Teenager Nominated 2009 Teen Choice Award Choice Summer TV Star : Male The Secret Life of the American Teenager Won Teen Choice Award Choice TV
Actor : Drama The Secret Life of the American Teenager Nominated Teen Choice Award Teen Choice Award The Secret Life of the American Teenager Nominated 2011
Teen Choice Award Choice TV Actor : Drama The Secret Life of the American Teenager Nominated 2012 Teen Choice Award Choice Summer TV Star : Male The Secret Life
of the American Teenager Nominated References ( edit ) Jump up ^ `` Daren Maxwell Kagasoff - California , Birth Index '' . FamilySearch . Retrieved 24 February
2015 . Jump up ^ `` Barry H Kagasoff mentioned in the record of Barry H Kagasoff and Elise Levy '' . FamilySearch . Retrieved 24 February 2015 . Jump up ^
Matsushita , Elaine ( 22 March 2009 ) .
</item 15>

<item 16>
Krysten Ritter
The Starz comedy - drama centers on a group of out - patient suicide survivors . She starred opposite Ben Barnes in the 2011 comedy film Killing Bono as the
manager of an Irish band . Directed by Nick Hamm , the film is based on Killing Bono : I Was Bono 's Doppleganger , a book about the early days of the Irish
rock band U2 . Beginning in January 2010 , the film 's shoot lasted for six weeks and moved from Belfast to London before returning to Belfast . Ritter starred
alongside Alicia Silverstone in the comedy horror film Vamps , written and directed by Amy Heckerling . She plays a New York City socialite turned into a
vampire by a vampire queen ( Sigourney Weaver ) . She also stars in the 2011 independent comedy film Life Happens , with Kate Bosworth and Rachel Bilson .
Co-written by Ritter with director Kat Coiro , the film is about two best friends dealing with the pregnancy and subsequent motherhood of Ritter 's character .
</item 16>

<item 17>
Daren Kagasoff
^ Jump up to : Ng , Philiana ( 3 June 2013 ) . `` ' Secret Life of the American Teenager ' : Daren Kagasoff on Series Finale ( Exclusive Video ) '' . The
Hollywood Reporter . Retrieved 24 February 2015 . Jump up ^ Hibberd , James ( 8 May 2013 ) . `` Fox rejects ' Delirium ' pilot starring Emma Roberts '' .
Entertainment Weekly . Retrieved 8 May 2013 . Jump up ^ Goldberg , Lesley ( 25 February 2013 ) . `` Fox 's ' Delirium ' Finds Co-Lead in ' Secret Life of the
American Teenager ' Star '' . The Hollywood Reporter . Retrieved 24 February 2015 . Jump up ^ The Deadline Team ( 4 December 2013 ) . `` Daren Kagasoff Joins '
Ouija ' '' . Deadline.com . Retrieved 5 February 2014 . Jump up ^ Thompson , Avery ( 12 November 2014 ) .
</item 17>

<item 18>
Josh Stewart
After Third Watch was cancelled , Stewart started filming a movie entitled Lenexa , 1 Mile ( released on DVD as Full Count ) , alongside William Baldwin ,
Michael Beach , Jennifer Hall , Timothy Ryan Hensel , Chris Klein , Austin Nichols , Jason Ritter , Michael Rooker , and Paul Wesley . This was also the
directing debut of Jason Wiles . After filming wrapped , Stewart began filming a new television series starring Courteney Cox Arquette entitled Dirt , for the
FX Network , where he played the character of Holt McLaren . On June 8 , 2008 , Cox Arquette announced that Dirt had been cancelled . During the 2010 - 2011
season , he appeared as Joshua in ABC 's No Ordinary Family . Most recently Josh Stewart has been on the USA Network series Shooter ( TV series ) ( season 2 ) .
He plays opposite Ryan Phillippe 's character Bob Lee Swagger . Josh portrays Solotov , a Chechen master sniper with whom Bob Lee has tangled with . A show
based on the 2007 film of the same name and the novel `` Point of Impact '' by Stephen Hunter .
</item 18>

<item 19>
Daren Kagasoff
Kagasoff graduated from Montclair Preparatory High School in 2005 where he played on his school 's baseball team . While attending school at San Francisco State
University , Kagasoff decided to become an actor . Career ( edit ) After deciding to return to Los Angeles , Kagasoff landed the lead role in a local theater
production of Suburbia , a play that the eponymous 1996 film was based upon . After studying acting , he began auditioning for television and film roles .
During one of his first auditions , he impressed producer Brenda Hampton so much that she hand - picked him to star as Ricky Underwood in the ABC Family series
The Secret Life of the American Teenager . The show ran for five seasons . It was announced on February 24 , 2013 that Kagasoff had been cast as Alex in the Fox
pilot Delirium , based on the novel by Lauren Oliver . However , the pilot was not picked up to series . Kagasoff co-starred as Trevor in the supernatural
horror film Ouija , directed by Stiles White and co-written by Juliet Snowden and White . The film was released in October 2014 .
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
=== END ITEM id=b62abbdf328eba6c ===

=== ITEM id=1d89924f635d5f69 ===
Gold sentences and facts:
Sentence 0: Teri Garr as Mrs. Ramsay , Alec 's mother
  Fact 0.0: Teri Garr played the role of Mrs. Ramsay
  Fact 0.1: Mrs. Ramsay is Alec's mother

Retrieved items:
<item 1>
The Black Stallion (film)
In 2002 , it was selected for preservation in the United States National Film Registry by the Library of Congress as being `` culturally , historically , or
aesthetically significant '' . Also , the film is recognized by American Film Institute in these lists : 2001 : AFI 's 100 Years ... 100 Thrills -- Nominated
2005 : AFI 's 100 Years of Film Scores -- Nominated 2006 : AFI 's 100 Years ... 100 Cheers -- # 64 Sequel , prequel and television series ( edit ) The film was
followed in 1983 by a sequel , The Black Stallion Returns , which also starred Reno . There was also a television series called The Adventures of the Black
Stallion which aired from 1990 to 1993 and starred Mickey Rooney and Richard Ian Cox . In 2003 , a 50 - minute prequel called The Young Black Stallion , was
shot and released for IMAX theaters . See also ( edit ) The Black Stallion books References ( edit ) Jump up ^ `` The Black Stallion , Box Office Information ''
. The Numbers .
</item 1>

<item 2>
The Black Stallion (film)
Alec 's father rescues Alec from his attacker but the life jacket is lost and father & son are separated . The black stallion breaks free from his compartment
and then jumps into the sea . Alec himself is swept overboard by a gigantic wave . Once in the water , he swims toward the stallion and managed to grab hold of
the ropes that were previously restraining the stallion . Alec wakes on the shore of a deserted island and starts to explore . He finds the stallion caught in
his restraints with the ropes stuck between the rocks . With his knife , Alec manages to free the stallion once again and the stallion runs away . For a time ,
the two keep their distance . Alec discovers means to survive by catching fish and seaweed . As Alec suddenly faces a cobra eye to eye , the Black comes to the
rescue and kills the snake , only to run off again . By now , Alec decides to try to get closer to the horse and offer him some seaweed . The hungry stallion
finds himself unable to resist , but visibly struggles with his distrust for humans .
</item 2>

<item 3>
The Black Stallion (film)
The Black stallion ( film ) - wikipedia The Black stallion ( film ) Jump to : navigation , search The Black Stallion 1979 poster Directed by Carroll Ballard
Produced by Fred Roos Francis Ford Coppola Tom Sternberg Screenplay by Melissa Mathison Jeanne Rosenberg William D. Wittliff Based on The Black Stallion by
Walter Farley Starring Kelly Reno Mickey Rooney Teri Garr Music by Carmine Coppola Cinematography Caleb Deschanel Edited by Robert Dalva Production company
American Zoetrope Distributed by United Artists Release date October 17 , 1979 ( 1979 - 10 - 17 ) Running time 118 minutes Country United States Language
English Budget $2.7 million Box office $37.8 million The Black Stallion is a 1979 American adventure film based on the 1941 classic children 's novel The Black
Stallion by Walter Farley . But the film starts in 1946 , five years after the book was published . It tells the story of Alec Ramsey , who is shipwrecked on a
deserted island with a wild Arabian stallion whom he befriends .
</item 3>

<item 4>
The Black Stallion (film)
American Film Institute . Retrieved 2016 - 08 - 20 . External links ( edit ) Official website The Black Stallion on IMDb The Black Stallion at AllMovie The
Black Stallion at Rotten Tomatoes The Black Stallion at Box Office Mojo The Black Stallion at the TCM Movie Database The Black Stallion by Walter Farley Books
The Black Stallion book series Films The Black Stallion ( 1979 ) The Black Stallion Returns ( 1983 ) The Young Black Stallion ( 2003 ) Television The Adventures
of the Black Stallion ( 1990 - 1993 ) Related Cass Ole El Mokhtar Docs Keepin Time Films directed by Carroll Ballard The Black Stallion ( 1979 ) Never Cry Wolf
( 1983 ) Nutcracker : The Motion Picture ( 1986 ) Wind ( 1992 ) Fly Away Home ( 1996 ) Duma ( 2005 ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 4>

<item 5>
The Black Stallion (film)
1 John Buchanan as Jockey No. 2 Kristen Vigard as Becky Fausto Tozzi as Rescue Captain John Karlsen as Archeologist Leopoldo Trieste as Priest Frank Cousins as
African Chieftain Don Hudson as Zaurog Marne Maitland as Drake Captain Tom Dahlgren as Veterinarian Horses ( edit ) Cass Ole , a champion Arabian stallion , was
featured in most of the movie 's scenes , with Fae Jur , another black Arabian stallion , being his main double . Fae Jur 's main scene is the one where Alec is
trying to gain the trust of the Black on the beach . Two other stunt doubles were used for running , fighting and swimming scenes . El Mokhtar , an Egyptian
Arabian racehorse , was the producers ' first choice to portray the Black , but they were unable to secure his services for the film from his owners , who
declined any offers . He does appear in The Black Stallion Returns , alongside Cass Ole , by which time the studio bought out the syndicate of owners in order
to secure El Mokhtar 's services .
</item 5>

<item 6>
The Black Stallion (film)
He falls behind , but the Black wo n't stop . When Alec regains his balance , the Black is well on his way to catch up with his opponents . Alec now encourages
the Black to run as fast as he can , remembering the wild rides on the island , as they catch up . The Black eventually wins by two lengths . Cast ( edit )
Kelly Reno as Alec Ramsay Mickey Rooney as Henry Dailey Teri Garr as Mrs. Ramsay , Alec 's mother Hoyt Axton as Mr. Ramsay , Alec 's father Clarence Muse as
Snoe Michael Higgins as Jim Neville Ed McNamara as Jake Doghmi Larbi as Arab John Burton as Jockey No. 1 John Buchanan as Jockey No.
</item 6>

<item 7>
The Black Stallion (film)
After being rescued , they are set on entering a race challenging two champion horses . The film is adapted by Melissa Mathison , Jeanne Rosenberg and William
D. Wittliff . It is directed by Carroll Ballard . The movie stars Kelly Reno , Mickey Rooney , Teri Garr , Hoyt Axton , and the Arabian horse Cass Ole . The
film features music by Carmine Coppola , the father of Hollywood producer Francis Ford Coppola , who was the executive producer of the film . Contents ( hide )
1 Plot 2 Cast 2.1 Horses 3 Awards and honors 3.1 Academy Awards 3.2 Golden Globe Awards 3.3 British Academy Awards 3.4 LA Film Critics Awards 3.5 Others 4
Sequel , prequel and television series 5 See also 6 References 7 External links Plot ( edit ) In 1946 Alec Ramsey is aboard the steamer Drake off the coast of
North Africa , where he sees a wild black stallion being forced into a makeshift stable compartment and heavily restrained by ropes leading to his halter .
</item 7>

<item 8>
The Black Stallion (film)
wikipedia.org/w/index.php?title=The_Black_Stallion_(film)&oldid=836268326 '' Categories : 1979 films English - language films American children 's films Films
about horses United States National Film Registry films United Artists films American Zoetrope films Directorial debut films Films shot in Sardinia Films
directed by Carroll Ballard Films that won the Best Sound Editing Academy Award Horse racing films Screenplays by Melissa Mathison American films Films set on
islands Films set in 1946 Hidden categories : Pages using div col with deprecated parameters Talk Contents About Wikipedia Català Dansk Deutsch Español فارسی
Français Bahasa Indonesia Italiano Bahasa Melayu Nederlands 日本 語 Polski Português Русский Svenska 6 more Edit links This page was last edited on 13 April 2018 ,
at 18 : 25 . About Wikipedia
</item 8>

<item 9>
The Black Stallion (film)
Henry allows Alec to keep the Black in his barn . When Alec wonders how fast the Black is , Alec and Henry decide to train the Black for the racetrack , while
Henry teaches Alec how to be a jockey . The Black surprises Henry with his speed . Henry immediately starts plotting to get the Black into a match race between
two of the country 's current champions , to be held at Santa Anita , California . To do that , he sets up a secret demonstration at night where the press can
witness his speed , keeping the identity of Alec and the Black secret . The news about the mystery horse is soon widespread and the Black is entered into the
race . The race is the most anticipated horse - racing event of the year . Before the two champions and the Black enter the starting gate , the Black gets into
a fight with one of his opponents , wounding his leg . Alec does not see the wound until he is in the gate . As he dismounts , the bell rings and the horses
take off . Alec desperately tries to stay on his horse and trying to stop him . He falls behind , but the Black wo n't stop .
</item 9>

<item 10>
The Black Stallion (film)
The hungry stallion finds himself unable to resist , but visibly struggles with his distrust for humans . Eventually , the hunger wins and he takes Alec 's
offer ; their bond has been sealed and the two are now inseparable . Alec even manages to ride the unbroken horse , after many times falling off the horse . One
day , a fishing ship arrives , rescuing both Alec and the stallion . Back home in Flushing , NY , Alec is given a hero 's welcome . The Black has a temporary
home in Alec 's backyard , but a garbage man not knowing that there is a wild horse in the backyard is chased by the Black , who races off down the street after
being spooked by a passing car . Alec chases after him through every part of town , but loses track of him . The next day , Alec meets Snoe ( and Napoleon ) who
tell him where the Black is . Alec finds the stallion in the barn of Henry Dailey , a retired jockey and racehorse trainer , who apparently spent all night
catching the Black . Henry allows Alec to keep the Black in his barn .
</item 10>
=== END ITEM id=1d89924f635d5f69 ===

=== ITEM id=d88da0795795e26a ===
Gold sentences and facts:
Sentence 0: Health or vitality is an attribute assigned to entities , such as the player character , enemies and objects within a role - playing or video game , that indicates its state in combat . Health is usually measured in hit points or health points , shortened to HP . When the HP of a player character reaches zero , the player may lose a life or their character might become incapacitated or die . When the HP of an enemy reaches zero , it may be defeated or die and the player is usually rewarded in some way .
  Fact 0.0: Health or vitality is an attribute assigned to entities in a role-playing or video game.
  Fact 0.1: Health or vitality is assigned to entities such as the player character, enemies, and objects.
  Fact 0.2: Health or vitality indicates the state of an entity in combat.
  Fact 0.3: Health is usually measured in hit points or health points.
  Fact 0.4: Hit points or health points are shortened to HP.
  Fact 0.5: When the HP of a player character reaches zero, the player may lose a life.
  Fact 0.6: When the HP of a player character reaches zero, the character might become incapacitated or die.
  Fact 0.7: When the HP of an enemy reaches zero, the enemy may be defeated or die.
  Fact 0.8: When the HP of an enemy reaches zero, the player is usually rewarded in some way.

Retrieved items:
<item 1>
This excerpt is mainly the Battle of Lake Erie article’s references and end matter, not an account of the battle. It lists sources on the 1812–13 Lake Erie
campaign and Oliver Hazard Perry, further reading, historical-source links, and related War of 1812 battles. The battle is categorized as a 1813 naval conflict
involving the United States and Canada; the page was last edited in 2017.
</item 1>

<item 2>
Health (gaming)
US Navy used similar concept in their tactical war games already in 1920s and 1930s . In their simulation each ship had Life parameter . The unit of Life of the
ship was a number of `` equivalent penetrative 14 - inch shell hits '' . The Navy considered ie. that Kongō - class battlecruiser had 12 Life points and Nagato
- class battleship had 18.8 . A visual power meter representing stamina was used in Nintendo 's 1983 arcade game Punch - Out ! ! and Data East 's 1981 DECO
Cassette System arcade game Flash Boy . Usage ( edit ) In action video games as well as in role - playing games , health points can usually be depleted by
attacking the entity . A defense attribute might reduce the amount of HP that is lost when a character is damaged . It is common in role - playing games for a
character 's maximum health and defense attributes to be gradually raised as the character levels up . In game design , it is deemed important that a player is
aware of it when they are losing health , each hit playing a clear sound effect .
</item 2>

<item 3>
Harry Potter (film series)
19 November 2010 . Retrieved 30 September 2012 . Jump up ^ `` A Wizard Comes Of Age '' . Retrieved 29 September 2012 . ^ Jump up to : `` Kodak Celebrates the
Oscars ® Feature : Harry Potter and the Deathly Hallows -- Part 1 '' . Kodak . Archived from the original on 25 May 2013 . Retrieved 29 September 2012 . Jump up
^ `` Deathly Hallows to Be Shot Using `` Loads of Hand - Held Cameras , '' Tom Felton Talks Sectumsempra in Half - Blood Prince `` . The Leaky Cauldron. 31
March 2009 . Retrieved 31 March 2009 . Jump up ^ `` Lensers are n't afraid of the dark '' . Variety . 12 December 2012 . Retrieved 30 September 2012 . What I
loved about the last film is that David pushed me to go dark , which all cinematographers love to do . And usually you 're fighting with the producers ( about
the look ) but they all wanted it dark and atmospheric , too .
</item 3>

<item 4>
Harry Potter (film series)
In 2006 , Nicholas Hooper started work on the score to Order of the Phoenix by reuniting with director David Yates . Hooper also composed the soundtrack to Half
- Blood Prince but decided not to return for the final films . In January 2010 , Alexandre Desplat was confirmed to compose the score for Harry Potter and the
Deathly Hallows -- Part 1 . The film 's orchestration started in the summer with Conrad Pope , the orchestrator on the first three Harry Potter films ,
collaborating with Desplat . Pope commented that the music `` reminds one of the old days . '' Desplat returned to score Harry Potter and the Deathly Hallows --
Part 2 in 2011 . Director David Yates stated that he wanted John Williams to return to the series for the final installment , but their schedules did not align
due to the urgent demand for a rough cut of the film . The final recording sessions of Harry Potter took place on 27 May 2011 at Abbey Road Studios with the
London Symphony Orchestra , orchestrator Conrad Pope , and composer Alexandre Desplat .
</item 4>

<item 5>
Harry Potter (film series)
Even though Prisoner of Azkaban was the final film produced by 1492 Pictures , Heyday Films continued with the franchise and collaborated with Patalex IV
Productions in 2005 . The sixth film in the series , Half - Blood Prince , was the most expensive film to produce as of 2009 . Warner Bros. split the seventh
and final novel in the series , Deathly Hallows , into two cinematic parts . The two parts were filmed back - to - back from early 2009 to summer 2010 , with
the completion of reshoots taking place on 21 December 2010 ; this marked the end of filming Harry Potter . Heyman stated that Deathly Hallows was `` shot as
one film '' but released in two feature - length parts . Tim Burke , the visual effects supervisor of the series , said of the production on Harry Potter , ``
It was this huge family ; I think there were over 700 people working at Leavesden , an industry in itself . '' David Heyman said , `` When the first film opened
, no way did I think we 'd make eight films .
</item 5>

<item 6>
Health (gaming)
In video games , health can also be displayed graphically , such as with a bar that empties itself when an entity loses health ( a health bar , typically red )
, icons that are `` chipped away '' , or in more novel ways . Contents ( hide ) 1 History 2 Usage 2.1 Regeneration 3 Display 4 References History ( edit )
Dungeons & Dragons co-creator Dave Arneson described the origin of hit points in a 2002 interview . When Arneson was adapting the medieval wargame Chainmail (
1971 ) to a fantasy setting , a process that with Gary Gygax would lead to Dungeons & Dragons , he saw that the emphasis of the gameplay was moving from large
armies to small groups of heroes and eventually to the identification of one player and one character that is essential to role - playing as it was originally
conceived . Players became attached to their heroes and did not want them to die every time they lost a die roll . Players were thus given multiple hit points
which were incrementally decreased as they took damage . Arneson took the concept , along with armor class , from a set of a naval American Civil War game 's
rules .
</item 6>

<item 7>
Harry Potter (film series)
Draco Malfoy struggles to carry out a deed presented to him by Voldemort . Meanwhile , Dumbledore and Harry secretly work together to discover the method on how
to destroy the Dark Lord once and for all . Harry Potter and the Deathly Hallows -- Part 1 ( 2010 ) Main article : Harry Potter and the Deathly Hallows -- Part
1 The Potters ' Cottage from the final film . After unexpected events at the end of the previous year , Harry , Ron , and Hermione are entrusted with a quest to
find and destroy Lord Voldemort 's secret to immortality -- the Horcruxes . It is supposed to be their final year at Hogwarts , but the collapse of the Ministry
of Magic and Voldemort 's rise to power prevents them from attending . The trio undergo a long journey with many obstacles in their path including Death Eaters
, Snatchers , the mysterious Deathly Hallows , and Harry 's connection with the Dark Lord 's mind becoming ever stronger .
</item 7>

<item 8>
Harry Potter (film series)
Jump up ^ MuggleNet ( 19 January 2010 ) . `` CONFIRMED -- Desplat for DH '' . Mugglenet.com . Retrieved 2 March 2011 . Jump up ^ `` Pope on Desplat 's HP7 Pt. 1
Score '' . Snitchseeker.com. 28 August 2010 . Retrieved 2 March 2011 . Jump up ^ `` Alexandre Desplat -- Composer of Part 1 and 2 ( NOTE : Click `` About the
Movie '' , then `` Filmmakers '' , then `` Alexandre Desplat '' ) `` . Harrypotter.warnerbros.com . Retrieved 2 March 2011 . Jump up ^ MuggleNet ( 12 November
2010 ) . `` Yates on Williams , Part 2 '' . Mugglenet.com . Retrieved 2 March 2011 . Jump up ^ `` Conrad Pope '' . www.facebook.com . Jump up ^ `` Framestore -
We are Framestore . Extraordinary images , extraordinary talent '' . Framestore .
</item 8>

<item 9>
Harry Potter (film series)
Campaignlive.co.uk . Retrieved 19 October 2017 . ^ Jump up to : Dargis , Manohla ; Scott , A.O. ( 15 July 2007 ) . `` Harry Potter and the Four Directors '' .
The New York Times . Retrieved 29 July 2011 . ^ Jump up to : `` Harry Potter at Leavesden '' . WB Studio Tour . Archived from the original on 10 February 2014 .
Retrieved 16 September 2012 . Jump up ^ `` Warner Bros. Plans Two - Part Film Adaptation of `` Harry Potter and the Deathly Hallows '' to Be Directed by David
Yates `` . Business Wire. 13 March 2008 . Retrieved 6 September 2012 ... expand the screen adaptation of Harry Potter and the Deathly Hallows and release the
film in two parts . Jump up ^ Boucher , Geoff ; Eller , Claudia ( 7 November 2010 ) . `` The end nears for ' Harry Potter ' on film '' . Los Angeles Times .
Retrieved 3 January 2010 .
</item 9>

<item 10>
Harry Potter (film series)
The fifth film , Harry Potter and the Order of the Phoenix , was released by Warner Bros. on 11 July 2007 in English - speaking countries , except for the UK
and Ireland , which released the movie on 12 July . The sixth , Harry Potter and the Half - Blood Prince , was released on 15 July 2009 to critical acclaim and
finished its theatrical run ranked as the number two grossing film of 2009 on the worldwide charts . The final novel , Harry Potter and the Deathly Hallows ,
was split into two cinematic parts : Part 1 was released on 19 November 2010 , and Part 2 , the conclusion to both the final film and the series , was released
on 15 July 2011 . Part 1 was originally scheduled to be released in 3D and 2D , but due to a delay in the 3D conversion process , Warner Bros. released the film
only in 2D and IMAX cinemas . However , Part 2 was released in 2D and 3D cinemas as originally planned .
</item 10>

<item 11>
The references document box-office performance for the Harry Potter film series, citing Box Office Mojo, The Numbers, Warner Bros., and news outlets. They
report that the films earned about $7 billion, note that *Deathly Hallows – Part 1* became the series’ top earner at the time, and mention a 2016 one-week IMAX
re-release. Sources cover individual films from *Philosopher’s Stone* through *Order of the Phoenix*.
</item 11>

<item 12>
In games, health (HP or vitality) measures an entity’s ability to withstand damage. At zero HP, a player may lose a life, become incapacitated, or die; enemies
and destructible objects are typically defeated or destroyed. Health can be shown numerically or through bars, icons, or visual effects. The hit-point concept
developed from tabletop wargaming and Dungeons & Dragons, letting characters survive multiple hits. Health may increase with levels, be restored using items or
rests, or regenerate automatically
</item 12>

<item 13>
Harry Potter (film series)
Harry Potter and the Deathly Hallows -- Part 2 ( 2011 ) Main article : Harry Potter and the Deathly Hallows -- Part 2 After destroying one Horcrux and
discovering the significance of the three Deathly Hallows , Harry , Ron and Hermione continue to seek the other Horcruxes in an attempt to destroy Voldemort ,
who has now obtained the powerful Elder Wand . The Dark Lord discovers Harry 's hunt for Horcruxes and launches an attack on Hogwarts School , where the trio
return for one last stand against the dark forces that threaten the Wizarding and Muggle worlds . Release The rights for the first four novels in the series
were sold to Warner Bros. for £ 1,000,000 by J.K. Rowling . After the release of the fourth book in July 2000 , the first film , Harry Potter and the
Philosopher 's Stone , was released on 16 November 2001 . In its opening weekend , the film grossed $90 million in the United States alone , which set a record
opening worldwide . The succeeding three motion picture adaptations followed suit in financial success , while garnering positive reviews from fans and critics
.
</item 13>

<item 14>
Health (gaming)
Health ( Gaming ) - wikipedia Health ( Gaming ) Jump to : navigation , search A health bar , a possible representation of the health of a character . Health or
vitality is an attribute assigned to entities , such as the player character , enemies and objects within a role - playing or video game , that indicates its
state in combat . Health is usually measured in hit points or health points , shortened to HP . When the HP of a player character reaches zero , the player may
lose a life or their character might become incapacitated or die . When the HP of an enemy reaches zero , it may be defeated or die and the player is usually
rewarded in some way . Any entity within a game could have a health value , including the player character , non-player characters and objects . Indestructible
entities have no diminishable health value . Health might be displayed as a numeric value , such as `` 50 / 100 '' . Here , the first number indicates the
current amount of HP an entity has and the second number indicates the entity 's maximum HP .
</item 14>

<item 15>
The fifth Harry Potter film, *Order of the Phoenix*, opened in July 2007, and the sixth, *Half-Blood Prince*, in July 2009; the latter earned critical acclaim
and ranked second worldwide that year. The final novel became two films: *Deathly Hallows—Part 1* (November 2010) and Part 2 (July 2011). Part 1’s planned 3D
release was dropped after conversion delays; Part 2 appeared in
</item 15>

<item 16>
Health (gaming)
This mechanic initially appeared in action role - playing games , with early examples including the Hydlide series , the Ys series , and Woody Poco . In Woody
Poco , the rate at which health recharges is based on food level . In Hydlide and Ys , the player character has to stand still for their health to automatically
regenerate . This system was popularized in first - person shooters by Halo : Combat Evolved ( 2001 ) , though regenerating health in The Getaway ( 2002 ) has
been cited to be more comparable to later use of the mechanic in first - person shooters . Display ( edit ) Heart - shaped icons can indicate the amount of
health a player has left . The way health is displayed on the screen has an effect on the player . Many games only show the health of the player character ,
while keeping the health of enemies hidden . This is done in the Legend of Zelda series , Minecraft and Monster Hunter series to keep the player 's progress in
defeating their enemy unclear and therefore exciting . In these games , the fact that the enemies are being damaged is indicated by their behavior .
</item 16>

<item 17>
Harry Potter (film series)
Extraordinary images , extraordinary talent '' . Framestore . Jump up ^ `` Cinesite , HP 1 -- 7 '' . Cinesite.com . Archived from the original on 18 December
2010 . Retrieved 2 March 2011 . Jump up ^ `` June 2010 Filming completed '' . Snitchseeker.com. 12 June 2010 . Retrieved 2 March 2011 . Jump up ^ `` 10 Years
Filming -- 24Dec2010 '' . Snitchseeker.com. 21 December 2010 . Retrieved 2 March 2011 . Jump up ^ MuggleNet ( 21 December 2010 ) . `` JK Title reveal '' .
Mugglenet.com . Retrieved 2 March 2011 . Jump up ^ `` Harry Potter and the Order of the Phoenix ( 2007 ) '' . IMDb.com . Jump up ^ `` WB Name Drops Big Titles
'' . ERCBoxOffice. 23 February 2009 . Archived from the original on 26 February 2009 .
</item 17>

<item 18>
Harry Potter (film series)
Metacritic . Retrieved 29 June 2009 . Jump up ^ `` Harry Potter and the Order of the Phoenix ( 2007 ) '' . Rotten Tomatoes . Retrieved 1 July 2016 . Jump up ^
`` Harry Potter and the Order of the Phoenix ( 2007 ) : Reviews '' . Metacritic . Retrieved 29 June 2009 . Jump up ^ `` Harry Potter and the Half - Blood Prince
( 2009 ) '' . Rotten Tomatoes . Retrieved 1 July 2016 . Jump up ^ `` Harry Potter and the Half - Blood Prince ( 2009 ) : Reviews '' . Metacritic . Retrieved 17
July 2009 . Jump up ^ `` Harry Potter and the Deathly Hallows - Part 1 ( 2010 ) '' . Rotten Tomatoes . Retrieved December 1 , 2013 . Jump up ^ `` Harry Potter
and the Deathly Hallows : Part I ( 2010 ) : Reviews '' . Metacritic . Retrieved 1 December 2010 .
</item 18>

<item 19>
Harry Potter (film series)
Harry is also beset by disturbing and realistic nightmares , while Professor Umbridge , a representative of Minister for Magic Cornelius Fudge , is the new
Defence Against the Dark Arts teacher . Harry becomes aware that Voldemort is after a prophecy which reveals : `` neither can live while the other survives '' .
The rebellion involving the students of Hogwarts , secret organisation Order of the Phoenix , the Ministry of Magic , and the Death Eaters begins . Harry Potter
and the Half - Blood Prince ( 2009 ) Main article : Harry Potter and the Half - Blood Prince ( film ) In Harry 's sixth year at Hogwarts , Lord Voldemort and
his Death Eaters are increasing their terror upon the Wizarding and Muggle worlds . Headmaster Albus Dumbledore persuades his old friend Horace Slughorn to
return to Hogwarts as a professor as there is a vacancy to fill . There is a more important reason , however , for Slughorn 's return . While in a Potions
lesson , Harry takes possession of a strangely annotated school textbook , inscribed ' This is the property of the Half - Blood Prince ' . Draco Malfoy
struggles to carry out a deed presented to him by Voldemort .
</item 19>

<item 20>
Harry Potter (film series)
Every facility is fully booked , and that was n't the case before Harry Potter . That 's really significant . '' Final filming See also : Production of Harry
Potter and the Deathly Hallows On 12 June 2010 , filming of the Deathly Hallows -- Part 1 and Deathly Hallows -- Part 2 was completed with actor Warwick Davis
stating on his Twitter account , `` The end of an Era -- today is officially the last day of principal photography on ' Harry Potter ' -- ever . I feel honoured
to be here as the director shouts cut for the very last time . Farewell Harry & Hogwarts , it 's been magic ! '' . However , reshoots of the epilogue scene were
confirmed to begin in the winter of 2010 . The filming was completed on 21 December 2010 , marking the official closure of filming the Harry Potter franchise .
Exactly four years earlier on that day , author J.K. Rowling 's official website revealed the title of the final novel in the series -- Harry Potter and the
Deathly Hallows . Films The Gryffindor Common Room was introduced in the first film .
</item 20>
=== END ITEM id=d88da0795795e26a ===
