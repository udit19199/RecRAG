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

=== ITEM id=06e7b8a354e9bd70 ===
Gold sentences and facts:
Sentence 0: James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
  Fact 0.0: James Cottriall was born on 1 January 1986 in Stratford upon Avon.
  Fact 0.1: James Cottriall is an English musician.
  Fact 0.2: James Cottriall is currently living in Los Angeles, California.
  Fact 0.3: James Cottriall became famous throughout Austria with the success of his first single, 'Unbreakable'.
  Fact 0.4: 'Unbreakable' spent twenty weeks in the Austrian top 40 charts in summer 2010.
  Fact 0.5: 'Unbreakable' was nominated for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
Sentence 1: "By Your Side" is a song by the English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital download on 20 May 2011. It entered the Austrian Singles Chart at number 31, and has peaked to number 24. The song was produced by Doug Petty.
  Fact 1.0: 'By Your Side' is a song by the English musician James Cottriall.
  Fact 1.1: 'By Your Side' is from James Cottriall's second studio album 'Love Is Louder'.
  Fact 1.2: 'By Your Side' was released in Austria as a digital download on 20 May 2011.
  Fact 1.3: 'By Your Side' entered the Austrian Singles Chart at number 31.
  Fact 1.4: 'By Your Side' has peaked at number 24.
  Fact 1.5: 'By Your Side' was produced by Doug Petty.

Retrieved items:
<item 1>
My Baby's Got Good Timing
"My Baby's Got Good Timing" is a song co-written and recorded by American country music artist Dan Seals. It was released in October 1984 as the second single
from his album "San Antone". It peaked at #2, thus becoming his first top 5 hit. The song was written by Seals and Bob McDill.
</item 1>

<item 2>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 2>

<item 3>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 3>

<item 4>
By Your Side (James Cottriall song)
"By Your Side" is a song by the English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital
download on 20 May 2011. It entered the Austrian Singles Chart at number 31, and has peaked to number 24. The song was produced by Doug Petty.
</item 4>

<item 5>
She's a Rainbow
``She's a Rainbow ''Single by the Rolling Stones from the album Their Satanic Majesties Request B - side`` 2000 Light Years from Home'' Released November 1967
(1967 - 11) (US single) 8 December 1967 (UK album) Format 7 - inch single Recorded 16 May 1967 Studio Olympic,
</item 5>

<item 6>
James Cottriall
James Cottriall (born 1 January 1986, Stratford upon Avon) is an English musician, currently living in Los Angeles, California. He became famous throughout
Austria with the success of his first single, "Unbreakable", which spent twenty weeks in the Austrian top 40 charts in summer 2010. "Unbreakable" was nominated
for the Song of the Year category at the 2010 Austrian music Amadeus Awards.
</item 6>

<item 7>
Beyoncé
Beyoncé Giselle Knowles - Carter (/ biːˈjɒnseɪ /; born September 4, 1981) is an American singer, songwriter, performer, and actress. Born and raised in Houston,
Texas, Beyoncé performed in various singing and dancing competitions as a child. She rose to fame in the late 1990s as lead singer of the R&B girl - group
Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best - selling girl groups in history. Their hiatus saw Beyoncé's
theatrical film debut in Austin Powers in Goldmember (2002) and the release of her debut album, Dangerously in Love (2003). The album established her as a solo
artist worldwide, debuting at number one on the US Billboard 200 chart and earning five Grammy Awards, and featured the Billboard Hot 100 number one singles
``Crazy in Love ''and`` Baby Boy''.
</item 7>

<item 8>
Smile (James Cottriall song)
"Smile" is a song by English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital download on 11
November 2011. It entered the Austrian Singles Chart at number 48, and has peaked to number 12.
</item 8>

<item 9>
You Take My Heart Away
You Take My Heart Away is the 22nd studio album from Shirley Bassey, released in 1977 on the United Artists Records label. The album peaked at #34 in the UK
album chart.
</item 9>

<item 10>
Joseph Crockett
Joseph "Joe" William Crockett (February 16, 1905 – July 11, 2001) was an American sport shooter who competed in the 1924 Summer Olympics.
</item 10>
=== END ITEM id=06e7b8a354e9bd70 ===

=== ITEM id=1e8878c0c46076fc ===
Gold sentences and facts:
Sentence 0: Carver was born in Clatskanie, Oregon, a mill town on the Columbia River, and grew up in Yakima, Washington, the son of Ella Beatrice (née Casey) and Clevie Raymond Carver. His father, a sawmill worker from Arkansas, was a fisherman and heavy drinker. Carver's mother worked on and off as a waitress and a retail clerk. His brother, James Franklin Carver, was born in 1943.
  Fact 0.0: Carver was born in Clatskanie, Oregon.
  Fact 0.1: Clatskanie, Oregon is a mill town on the Columbia River.
  Fact 0.2: Carver grew up in Yakima, Washington.
  Fact 0.3: Carver is the son of Ella Beatrice (née Casey) and Clevie Raymond Carver.
  Fact 0.4: Carver's father was a sawmill worker from Arkansas.
  Fact 0.5: Carver's father was a fisherman.
  Fact 0.6: Carver's father was a heavy drinker.
  Fact 0.7: Carver's mother worked on and off as a waitress.
  Fact 0.8: Carver's mother worked on and off as a retail clerk.
  Fact 0.9: Carver's brother, James Franklin Carver, was born in 1943.
Sentence 1: The bibliography of Raymond Carver consists of 72 short stories, 306 poems, a novel fragment, a one-act play, a screenplay co-written with Tess Gallagher, and 32 pieces of non-fiction (essays, a meditation, introductions, and book reviews). In 2009 the 17 stories collected in "What We Talk About When We Talk About Love" were published in their manuscript form, prior to Gordon Lish's extensive editing, under the title "Beginners".
  Fact 1.0: The bibliography of Raymond Carver consists of 72 short stories.
  Fact 1.1: The bibliography of Raymond Carver consists of 306 poems.
  Fact 1.2: The bibliography of Raymond Carver consists of a novel fragment.
  Fact 1.3: The bibliography of Raymond Carver consists of a one-act play.
  Fact 1.4: The bibliography of Raymond Carver consists of a screenplay co-written with Tess Gallagher.
  Fact 1.5: The bibliography of Raymond Carver consists of 32 pieces of non-fiction (essays, a meditation, introductions, and book reviews).
  Fact 1.6: In 2009, the 17 stories collected in 'What We Talk About When We Talk About Love' were published in their manuscript form.
  Fact 1.7: The 17 stories were published prior to Gordon Lish's extensive editing.
  Fact 1.8: The 17 stories were published under the title 'Beginners'.

Retrieved items:
<item 1>
Emma Kenney
Emma Rose Kenney (born September 14, 1999) is an American actress, best known for her portrayal of Debbie Gallagher on Shameless, a role she has held since
2011. Kenney played Harris Conner - Healy in the revival of the '80s /' 90s family sitcom Roseanne.
</item 1>

<item 2>
Duncan Tucker
Tucker was born in Arizona and graduated from New York University. After the short subject film "The Mountain King", which was screened at over 31 international
festivals, he wrote and directed his first feature film, "Transamerica". His book "Many Fish" is published by Ascent, and his photos and pictures are exhibited
at many New York art galleries.
</item 2>

<item 3>
Callie Torres
Callie and Arizona have a five - year relationship, ultimately marrying in the seventh season and divorcing in the eleventh season. Callie starts a new
relationship with Penny Blake and leaves to go to New York with her in the twelfth - season finale. Shonda Rhimes spoke on Ramirez's abrupt departure, saying,
``This one was different because it was n't a big planned thing. I had a different plan going and when Sara came in and said, 'I really need to take this
break,' I was lucky that we'd shot the end of the season with her going to New York. ''
</item 3>

<item 4>
The Bone Garden
The Bone Garden is a 2007 novel written by Tess Gerritsen, loosely part of the Jane Rizzoli / Maura Isles series.
</item 4>

<item 5>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 5>

<item 6>
Jacqueline MacInnes Wood
Jacqueline MacInnes Wood (born 17 April 1987) is a Canadian actress, disc jockey, singer and television host. She is best known for portraying Olivia Castle in
Final Destination 5 and Steffy Forrester in The Bold and the Beautiful, the latter earning her two Daytime Emmy Award nominations in 2012 and 2013.
</item 6>

<item 7>
List of 24 characters
Teri Bauer 24 character Leslie Hope as Teri Bauer First appearance Day 1 -- Episode 1 Last appearance Day 1 -- Episode 24 Portrayed by Leslie Hope Days
Information Spouse (s) Jack Bauer Children Kim Bauer
</item 7>

<item 8>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 8>

<item 9>
McLeod's Daughters (season 5)
In the fifth season finale, Tess has a recurring dream about Nick. Meanwhile, Stevie tries to put off her feelings about Alex, but ca n't do it anymore, so she
goes to lay it on the line. Alex and Sandra, however, suffer from Harry's dismissal of them and the moving on Nick, and the two end up in the shack Harry wants
renovated to lure Sally back. The shack catches on fire and Stevie is there to save them, but the timing for Alex is n't right for Stevie to tell him her
feelings. And, Jodi gets the DNA results back - she is Jack McLeod's daughter, but when she goes to tell Tess, Tess is sleeping. The two do not notice that
Nick's watch has started to tick again.
</item 9>

<item 10>
New York, I Love You XOXO
Gossip Girl follows the lives of a group of young adults coming from a wealthy background. In this final episode, the death of Bart Bass rushes Chuck Bass (Ed
Westwick) to marry Blair Waldorf (Leighton Meester) and the identity of Gossip Girl is revealed. A five - year flash forward takes place and shows the wedding
of Dan Humphrey (Penn Badgley) to Serena van der Woodsen (Blake Lively).
</item 10>

<item 11>
Sally Struthers
Sally Anne Struthers (born July 28, 1947) is an American actress, spokeswoman and activist. She played the roles of Gloria Stivic, the daughter of Archie and
Edith Bunker (played by Carroll O'Connor and Jean Stapleton) on All in the Family, for which she won two Emmy awards, and Babette on Gilmore Girls. She was the
voice of Charlene Sinclair on the ABC sitcom Dinosaurs and Rebecca Cunningham on the Disney animated series TaleSpin.
</item 11>

<item 12>
Camilla Luddington
Luddington has worked mainly in the United States. In February 2011, the Daily Mail described her as ``on the path to fame and fortune after being cast as
Catherine Middleton in William & Kate: The Movie, a TV movie about the relationship between Prince William and Catherine`` Kate ''Middleton. Luddington joined
the cast of the Showtime comedy - drama series Californication for its fifth season, playing a nanny. She also joined the cast of season five of the HBO vampire
drama True Blood, as Claudette Crane, a faerie. In July 2012, Luddington joined the cast of Grey's Anatomy as Dr. Jo Wilson in a recurring role. In June 2013 it
was announced that she would be a series regular from season ten onward. In October 2012, Camilla appeared on a Halloween special of E!'s popular fashion
programme, Fashion Police, alongside a panel of Joan Rivers, Kelly Osbourne, George Kotsiopoulos and Kris Jenner.
</item 12>

<item 13>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 13>

<item 14>
Adam-12
The personal lives of Malloy and Reed come up on occasion, and are always tied into their duties. Malloy is a bachelor who has at least two girlfriends during
the course of the series (the last being Judy (Aneta Corsaut)), while Reed is married to a woman named Jean (played by several actresses including Kristin
Nelson) and later becomes a father.
</item 14>

<item 15>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 15>

<item 16>
The Handmaid's Tale (TV series)
June Osborne, renamed Offred (Elisabeth Moss), is the Handmaid assigned to the home of the Gileadan Commander Fred Waterford (Joseph Fiennes) and his wife
Serena Joy (Yvonne Strahovski). Offred is subject to strict rules and constant scrutiny; an improper word or deed on her part can lead to brutal punishment.
Offred, who is named after her male master like all Handmaids, can remember the ``time before '', when she was married and had a daughter, a job, a bank
account, and her own name and identity, but all she can safely do now is follow the rules of Gilead in hopes that she can someday live free again and be
reunited with her daughter. The Waterfords, key players in the rise of Gilead, have their own conflicts with the realities of the society they have helped
create.
</item 16>

<item 17>
Tara Knowles
Tara Grace Knowles - Teller First appearance ``Pilot ''(2008) Last appearance`` A Mother's Work'' (2014) Created by Kurt Sutter Portrayed by Maggie Siff
Information Nickname (s) Doc Gender Female Occupation Attending Surgeon at St. Thomas Hospital Pediatric Surgery Neonatal Surgery Trauma Surgery Title M.D.
F.A.C.S. Spouse (s) Jax Teller Children Abel Teller Thomas Teller
</item 17>

<item 18>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 18>

<item 19>
Isabel Gillies
Isabel Gillies (born February 9, 1970 in New York City, New York) is an American author and former actress. She played Elliot Stabler's wife, Kathy, in Law &
Order: Special Victims Unit. Her memoir, ``Happens Every Day, ''was a New York Times bestseller, and her most recent book is the young adult novel Starry Night.
</item 19>

<item 20>
Gone Girl (novel)
When Nick and Amy both lose their jobs in New York, they relocate to Nick's hometown in Missouri to help take care of Nick's sick mother. This causes their
marriage to take a turn -- Amy loved their life in New York and hates living in the midwest, and she soon begins to resent Nick for making her move to his
hometown.
</item 20>

<item 21>
Marnie (film)
Margaret ``Marnie ''Edgar (Tippi Hedren) steals $10,000 from her employer's company safe and flees. She had used her charms on Sidney Strutt (Martin Gabel), a
tax consultant, to get a clerical job without references. After changing her appearance and identity, she makes a quick trip to a horse stable in Virginia,
where she keeps a horse named Forio, and then to Baltimore for a surprise visit to her mother, Bernice (Louise Latham). Though Bernice seems to care more for a
young neighbor named Jessie than she does for her own daughter, Marnie gives her money.
</item 21>

<item 22>
Tess of the D'Urbervilles (2008 TV serial)
Tess of the D'Urbervilles is a 4-hour BBC television adaptation of Thomas Hardy's book of the same name. The script is by David Nicholls. It tells the story of
Tess Durbeyfield, a low-born country girl whose family find they have noble connections.
</item 22>

<item 23>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 23>

<item 24>
Meg Griffin
Meg Griffin Family Guy character First appearance 1998 Pilot Pitch of Family Guy (Early version) ``Death Has a Shadow ''(Official version) Created by Seth
MacFarlane Voiced by Lacey Chabert (1999 -- 2000, 2011, 2012) Mila Kunis (1999 -- present) Tara Strong (singing voice) Information Occupation High school
student Family Peter Griffin (father) Lois Griffin (mother) Chris Griffin (brother) Stewie Griffin (brother) Brian Griffin (dog) Spouse (s) Dr. Michael Milano
(ex-fiancé) Nationality American
</item 24>

<item 25>
Ethan Cutkosky
Ethan Francis Cutkosky (born August 19, 1999) is an American actor, best known for his roles as Barto in The Unborn and as Carl Gallagher on the Showtime series
Shameless.
</item 25>

<item 26>
Keeping Up with the Joneses (film)
Jeff Gaffney (Zach Galifianakis) works as a Human Resources professional at a Defense contractor company called MBI, based in Atlanta. He and his wife Karen
(Isla Fisher) live in a nice cul - de-sac with their two children, who are away at summer camp. They make the acquaintance of their two new neighbors, Tim (Jon
Hamm) and Natalie Jones (Gal Gadot). Tim is a travel writer whose hobbies include glassblowing, and Natalie is a social media consultant, cooking blogger and
philanthropist. They are both impossibly good - looking, accomplished and stylish, yet overly friendly with the Gaffneys.
</item 26>

<item 27>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 27>

<item 28>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 28>

<item 29>
Mary Jo Catlett
Mary Jo Catlett (born September 2, 1938) is an American actress. She is notable for her role as housekeeper Pearl Gallagher on the television sitcom Diff'rent
Strokes, and currently for her role as Mrs. Puff in SpongeBob SquarePants, which she has held since the show's debut.
</item 29>

<item 30>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 30>

<item 31>
Taylor Armstrong
Taylor Armstrong Armstrong at the 2012 GQ Men of the Year Awards Shana Lynette Hughes (1971 - 06 - 10) June 10, 1971 (age 46) Independence, Kansas, United
States Residence Beverly Hills, California, United States Other names Shana Taylor, Shana Ford, Taylor Ford Occupation Television personality, philanthropist
Years active 2010 -- present Known for The Real Housewives of Beverly Hills Spouse (s) Russell Armstrong (2005 -- 2011; his death) John Bluher (2014 -- present)
Children
</item 31>

<item 32>
Emilie de Ravin
Emilie de Ravin (/ ˈɛməli də ˈrævɪn /; born 27 December 1981) is an Australian actress. She starred as Tess Harding on Roswell, Claire Littleton on the ABC
drama Lost, and as Belle on the ABC drama Once Upon a Time.
</item 32>

<item 33>
Scarlett O'Hara
Scarlett O'Hara Scarlett O'Hara as portrayed by Vivien Leigh in the 1939 film adaptation of Gone with the Wind First appearance Gone with the Wind Created by
Margaret Mitchell Portrayed by Vivien Leigh (Gone with the Wind) Joanne Whalley (Scarlett) Information Full name Katie Scarlett O'Hara Gender Female Family
Gerald O'Hara (father, deceased) Ellen Robillard O'Hara (mother, deceased) Susan Elinor ``Suellen ''O'Hara Benteen (sister) Caroline Irene`` Carreen'' O'Hara
(sister) Gerald O'Hara Jr. (name of 3 brothers, all deceased) Spouse (s) Charles Hamilton (1st; deceased) Frank Kennedy (2nd; deceased) Rhett Butler (3rd)
Children Wade Hampton Hamilton (son with Charles) Ella Lorena Kennedy (daughter with Frank) Eugenie Victoria ``Bonnie Blue ''Butler (daughter with Rhett;
deceased) Katie Colum`` Cat'' Butler (daughter with Rhett in Scarlett) Relatives Langston Butler (father - in - law named in Scarlett;
</item 33>

<item 34>
Temperance "Bones" Brennan
Brennan is best friends with her coworker, Angela, saying in the 6th - season premiere she loves Angela ``like a sister ''and is going to be an aunt to Hodgins'
and Angela's newborn child. It is revealed at the end of the season six finale`` The Change in the Game'' that Brennan is pregnant and the father is Booth.
</item 34>

<item 35>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 35>

<item 36>
One Thrilling Night
The newlywed country bumpkins from Connecticut, Mr. and Mrs. Horace Jason (John Beal and Wanda McKay), check into the Hotel Clarke in New York City, prepared to
spend their first night together as a married couple. It is also their first and last night before Horace joins the Army.
</item 36>

<item 37>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 37>

<item 38>
Lucy Fallon
Lucy Fallon Lucy Elizabeth Fallon (1995 - 11 - 13) 13 November 1995 (age 22) Blackpool, Lancashire, England Occupation Actress Years active 2015 -- present
Known for Coronation Street (2015 --) Home town Cleveleys, Lancashire, England
</item 38>

<item 39>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 39>

<item 40>
Peggy Olson
At the end of Season 1, which takes place just before Thanksgiving 1960, Peggy is promoted to Junior Copywriter, heading up the new Clearasil account. Just
after receiving the promotion, Peggy begins experiencing severe abdominal pain; she attributes it to a ``bad sandwich ''from the office cart and heads to St.
Mary's Hospital in Brooklyn. She is shocked and in denial when informed she's actually in labor. As she gets up to leave, she collapses, and the hospital staff
moves her into a hospital room in labor and delivery. She gives birth to a healthy baby boy, whom she refuses to hold or look at.
</item 40>

<item 41>
Emilie de Ravin
Emilie de Ravin (/ ˈɛməli də ˈrævɪn /; born 27 December 1981) is an Australian actress. She starred as Tess Harding on Roswell (2000 -- 2002), Claire Littleton
on the ABC drama Lost (2004 -- 2010), and as Belle on the ABC drama Once Upon a Time (2012 -- 2017, 2018).
</item 41>

<item 42>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 42>

<item 43>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 43>

<item 44>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 44>

<item 45>
Murphy Brown
In the show's 1991 -- 92 season, Murphy became pregnant. When her baby's father (ex-husband and current underground radical Jake Lowenstein) expressed his
unwillingness to give up his own lifestyle to be a parent, Murphy chose to have the child and raise it alone. Another major fiction - reality blending came at
Murphy's baby shower: the invited guests were journalists Katie Couric, Joan Lunden, Paula Zahn, Mary Alice Williams and Faith Daniels, who treated the
fictional Murphy and Corky as friends and peers.
</item 45>

<item 46>
The Chisholms
"The Chisholms" is akin to the unsuccessful 1977 NBC venture, "The Oregon Trail". In that series, Rod Taylor's character of Evan Thorpe, a widowed father,
leaves Illinois in 1842 to seek a new life for his three children in Oregon.
</item 46>

<item 47>
Cleveland Brown
In the earlier seasons of Family Guy, Cleveland frequently appeared alongside his wife Loretta Brown (voiced by Alex Borstein), until their divorce was
portrayed in the Family Guy season 4 episode ``The Cleveland -- Loretta Quagmire ''. The pilot episode of The Cleveland Show depicts Cleveland's farewell to the
familiar characters and settings of Family Guy. The Cleveland Show establishes its setting of Stoolbend, Virginia as Cleveland's childhood home town, and
introduces a new family and set of characters supporting Cleveland as lead. Following The Cleveland Show's cancellation in 2013, Cleveland returned to Family
Guy.
</item 47>

<item 48>
Beth Greene
Beth Greene is a fictional character from the American horror drama television series The Walking Dead, created by season two showrunner Glen Mazzara, and
portrayed by Emily Kinney. She is the daughter of veterinarian and farmer Hershel Greene and the younger half - sister of Maggie. The character has no specific
counterpart in the comic book series on which the show is based.
</item 48>

<item 49>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 49>

<item 50>
Aurora Teagarden
Bruce Dawson as John Queensland, an active member of the Real Murders Club who shares Aurora's passion to solve murders and later starts dating Aurora's mother
</item 50>
=== END ITEM id=1e8878c0c46076fc ===

=== ITEM id=27f7e38b20454bee ===
Gold sentences and facts:
Sentence 0: At the University of Arizona, where records have been kept since 1894, the record maximum temperature was 115 °F (46 °C) on June 19, 1960, and July 28, 1995, and the record minimum temperature was 6 °F (−14 °C) on January 7, 1913. There are an average of 150.1 days annually with highs of 90 °F (32 °C) or higher and an average of 26.4 days with lows reaching or below the freezing mark. Average annual precipitation is 11.15 in (283 mm). There is an average of 49 days with measurable precipitation. The wettest year was 1905 with 24.17 in (614 mm) and the driest year was 1924 with 5.07 in (129 mm). The most precipitation in one month was 7.56 in (192 mm) in July 1984. The most precipitation in 24 hours was 4.16 in (106 mm) on October 1, 1983. Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898 and March 1922.
  Fact 0.0: The University of Arizona has kept weather records since 1894.
  Fact 0.1: The record maximum temperature at the University of Arizona was 115 °F (46 °C), set on June 19, 1960, and on July 28, 1995.
  Fact 0.2: The record minimum temperature at the University of Arizona was 6 °F (−14 °C), set on January 7, 1913.
  Fact 0.3: The University of Arizona has an average of 150.1 days annually with highs of 90 °F (32 °C) or higher.
  Fact 0.4: The University of Arizona has an average of 26.4 days with lows reaching or below the freezing mark.
  Fact 0.5: Average annual precipitation at the University of Arizona is 11.15 in (283 mm).
  Fact 0.6: The University of Arizona has an average of 49 days with measurable precipitation.
  Fact 0.7: The wettest year at the University of Arizona was 1905, with 24.17 in (614 mm).
  Fact 0.8: The driest year at the University of Arizona was 1924, with 5.07 in (129 mm).
  Fact 0.9: The most precipitation in one month at the University of Arizona was 7.56 in (192 mm), in July 1984.
  Fact 0.10: The most precipitation in 24 hours at the University of Arizona was 4.16 in (106 mm), on October 1, 1983.
  Fact 0.11: Annual snowfall at the University of Arizona averages 0.7 in (1.8 cm).
  Fact 0.12: The most snow in one year at the University of Arizona was 7.2 in (18 cm), in 1987.
  Fact 0.13: The most snow in one month at the University of Arizona was 6.0 in (15 cm), in January 1898 and in March 1922.
Sentence 1: Drexel Heights is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 27,749 at the 2010 census.
  Fact 1.0: Drexel Heights is a census-designated place (CDP) in Pima County, Arizona, United States.
  Fact 1.1: Drexel Heights had a population of 27,749 at the 2010 census.
Sentence 2: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 2.0: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona.
  Fact 2.1: Pima County Natural Resources, Parks and Recreation manages the natural resources, parks, and recreation offerings within Pima County.
  Fact 2.2: Tucson, AZ is included within Pima County.

Retrieved items:
<item 1>
Drexel Heights, Arizona
Drexel Heights is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 27,749 at the 2010 census.
</item 1>

<item 2>
La Paz Valley, Arizona
La Paz Valley is a census-designated place in La Paz County, Arizona, United States. Its population was 699 as of the 2010 census.
</item 2>

<item 3>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 3>

<item 4>
Tucson, Arizona
At the University of Arizona, where records have been kept since 1894, the record maximum temperature was 115 °F (46 °C) on June 19, 1960, and July 28, 1995,
and the record minimum temperature was 6 °F (−14 °C) on January 7, 1913. There are an average of 150.1 days annually with highs of 90 °F (32 °C) or higher and
an average of 26.4 days with lows reaching or below the freezing mark. Average annual precipitation is 11.15 in (283 mm). There is an average of 49 days with
measurable precipitation. The wettest year was 1905 with 24.17 in (614 mm) and the driest year was 1924 with 5.07 in (129 mm). The most precipitation in one
month was 7.56 in (192 mm) in July 1984. The most precipitation in 24 hours was 4.16 in (106 mm) on October 1, 1983. Annual snowfall averages 0.7 in (1.8 cm).
</item 4>

<item 5>
Pima County Natural Resources, Parks and Recreation
Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation
offerings within Pima County including Tucson, AZ.
</item 5>

<item 6>
Horse Mesa Dam
The Horse Mesa Dam is a concrete thin arch dam located in the Superstition Mountains, northeast of Phoenix in Maricopa County, Arizona.
</item 6>

<item 7>
Phoenix, Arizona
Phoenix has a subtropical desert climate (Köppen climate classification BWh), typical of the Sonoran Desert. Phoenix has long, extremely hot summers and short,
mild to warm winters. The city is located within the sunniest region in the world. Measuring 3,872 hours of bright sunshine annually, Phoenix receives the most
sunshine of any major city on Earth. Average high temperatures in summer are the hottest of any major city in the United States. On average, there are 107 days
annually with a high of at least 100 ° F (38 ° C) including most days from late May through early October. Highs top 110 ° F (43 ° C) an average of 18 days
during the year. On June 26, 1990, the temperature reached an all - time recorded high of 122 ° F (50 ° C). Despite the city's claim to the most extreme heat in
summer, however, it does not have the highest average annual temperature in the contiguous United States. In that respect, it comes second to Miami; Phoenix has
an average daily temperature of 75 ° F (24 ° C), compared to Miami's 77 ° F (25 ° C).
</item 7>

<item 8>
Tucson, Arizona
Annual snowfall averages 0.7 in (1.8 cm). The most snow in one year was 7.2 in (18 cm) in 1987. The most snow in one month was 6.0 in (15 cm) in January 1898
and March 1922.
</item 8>

<item 9>
Philadelphia
The January daily average is 33.0 °F (0.6 °C), though, in a normal winter, the temperature frequently rises to 50 °F (10 °C) during thaws and dips to 10 °F (−12
°C) for 2 or 3 nights. July averages 78.1 °F (25.6 °C), although heat waves accompanied by high humidity and heat indices are frequent; highs reach or exceed 90
°F (32 °C) on 27 days of the year. The average window for freezing temperatures is November 6 thru April 2, allowing a growing season of 217 days. Early fall
and late winter are generally dry; February's average of 2.64 inches (67 mm) makes it the area's driest month. The dewpoint in the summer averages between 59.1
°F (15 °C) to 64.5 °F (18 °C).
</item 9>

<item 10>
Summit, Arizona
Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
</item 10>
=== END ITEM id=27f7e38b20454bee ===

=== ITEM id=ea286c91e009fb3d ===
Gold sentences and facts:
Sentence 0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 0.0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 0.1: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 0.2: The cotton gin made short-staple cotton profitable.
  Fact 0.3: Short-staple cotton was more easily grown in the upland areas.
  Fact 0.4: Cotton quickly became South Carolina's major export commodity.
  Fact 0.5: The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted.
  Fact 0.6: Slaves were the primary labor force within Charleston.
  Fact 0.7: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 1: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 1.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 1.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 1.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 2: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 2.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 2.1: WWNQ serves the Columbia, South Carolina market.
  Fact 2.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 2.3: WWNQ broadcasts a country music format branded as 94.3 The Dude.
Sentence 3: Mary Chesnut's Civil War is an annotated collection of the diaries of Mary Boykin Chesnut, an upper-class planter who lived in South Carolina during the American Civil War. The diaries were extensively annotated by historian C. Vann Woodward and published by Yale University Press in 1981. For his work on the book, Woodward was awarded the 1982 Pulitzer Prize for History.
  Fact 3.0: Mary Chesnut's Civil War is an annotated collection of the diaries of Mary Boykin Chesnut.
  Fact 3.1: Mary Boykin Chesnut was an upper-class planter who lived in South Carolina during the American Civil War.
  Fact 3.2: The diaries were extensively annotated by historian C. Vann Woodward.
  Fact 3.3: The annotated diaries were published by Yale University Press in 1981.
  Fact 3.4: Woodward was awarded the 1982 Pulitzer Prize for History for his work on the book.

Retrieved items:
<item 1>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 1>

<item 2>
Columbia Bar
The Columbia Bar, also frequently called the Columbia River Bar, is a system of bars and shoals at the mouth of the Columbia River spanning the U.S. states of
Oregon and Washington. The bar is about 3 miles (5 km) wide and 6 miles (10 km) long.
</item 2>

<item 3>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 3>

<item 4>
Charleston, South Carolina
The Charleston-North Charleston-Summerville Metropolitan Statistical Area consists of three counties: Charleston, Berkeley, and Dorchester. As of the 2013 U.S.
Census, the metropolitan statistical area had a total population of 712,239 people. North Charleston is the second-largest city in the Charleston-North
Charleston-Summerville Metropolitan Statistical Area and ranks as the third-largest city in the state; Mount Pleasant and Summerville are the next-largest
cities. These cities combined with other incorporated and unincorporated areas along with the city of Charleston form the Charleston-North Charleston Urban Area
with a population of 548,404 as of 2010. The metropolitan statistical area also includes a separate and much smaller urban area within Berkeley County, Moncks
Corner (with a 2000 population of 9,123).
</item 4>

<item 5>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 5>

<item 6>
Garden City, South Carolina
Garden City, sometimes known as Garden City Beach, is a census-designated place (CDP) in Horry County, South Carolina, United States. The population was 9,209
at the 2010 census. Garden City Beach is located directly south of Surfside Beach. The developed part of the beach extends south beyond the limits of the Garden
City CDP, into Georgetown County, and ends on a peninsula at the mouth of Murrells Inlet.
</item 6>

<item 7>
Mary Chesnut's Civil War
Mary Chesnut's Civil War is an annotated collection of the diaries of Mary Boykin Chesnut, an upper-class planter who lived in South Carolina during the
American Civil War. The diaries were extensively annotated by historian C. Vann Woodward and published by Yale University Press in 1981. For his work on the
book, Woodward was awarded the 1982 Pulitzer Prize for History.
</item 7>

<item 8>
Forest Acres, South Carolina
Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South
Carolina, Metropolitan Statistical Area.
</item 8>

<item 9>
Richland County, South Carolina
The per capita income for the county was $25,805. About 10.0% of families and 14.5% of the population were below the poverty line, including 17.6% of those
under age 18 and 9.7% of those age 65 or over.
</item 9>

<item 10>
Charleston, South Carolina
Charleston is the oldest and largest city in the U.S. state of South Carolina, the county seat of Charleston County, and the principal city in the Charleston --
North Charleston -- Summerville Metropolitan Statistical Area. The city lies just south of the geographical midpoint of South Carolina's coastline and is
located on Charleston Harbor, an inlet of the Atlantic Ocean formed by the confluence of the Ashley and Cooper rivers. Charleston had an estimated population of
134,385 in 2016. The estimated population of the Charleston metropolitan area, comprising Berkeley, Charleston, and Dorchester counties, was 761,155 residents
in 2016, the third - largest in the state and the 78th - largest metropolitan statistical area in the United States.
</item 10>
=== END ITEM id=ea286c91e009fb3d ===
