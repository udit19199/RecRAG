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

=== ITEM id=24eb61f877dedd08 ===
Gold sentences and facts:
Sentence 0:  He has acted in a few Off Broadway productions and has made appearances on American television shows such as "", "Person of Interest" and "" and video games such as "Grand Theft Auto V", "Red Dead Redemption", "" and "Red Dead Revolver".
  Fact 0.0: This person has acted in a few Off Broadway productions.
  Fact 0.1: This person has made appearances on American television shows such as Person of Interest.
  Fact 0.2: This person has made appearances on an American television show whose title is blank in the sentence.
  Fact 0.3: This person has made appearances in video games such as Grand Theft Auto V.
  Fact 0.4: This person has made appearances in video games such as Red Dead Redemption.
  Fact 0.5: This person has made appearances in video games such as Red Dead Revolver.
  Fact 0.6: This person has made appearances in a video game whose title is blank in the sentence.
Sentence 1: Red Dead Redemption is a Western action-adventure video game developed by Rockstar San Diego and published by Rockstar Games.
  Fact 1.0: Red Dead Redemption is a Western action-adventure video game.
  Fact 1.1: Red Dead Redemption was developed by Rockstar San Diego.
  Fact 1.2: Red Dead Redemption was published by Rockstar Games.

Retrieved items:
<item 1>
List of accolades received by Grand Theft Auto V
Within twenty-four hours of its release, "Grand Theft Auto V" generated more than $815.7 million in worldwide revenue, equating to approximately 11.21 million
copies sold for Take Two.

 Three days after release, the game had surpassed one billion dollars in sales, making it the fastest selling entertainment product in history.
</item 1>

<item 2>
Grand Theft Auto: Vice City Stories
Grand Theft Auto: Vice City Stories is an open world action-adventure video game developed by Rockstar Leeds in conjunction with Rockstar North and published by
Rockstar Games.

 Released on 31 October 2006 for the PlayStation Portable and later for the PlayStation 2 on 5 March 2007.

 The game is the tenth instalment in the "Grand Theft Auto" series and the sixth and last game in the 3D universe.

 This was also the last game in the series to use well-known and Hollywood voice talent; "Grand Theft Auto IV" onward would instead use lesser-known and unknown
voice actors.

 It is a prequel to "" and successor to the previous PSP release, "".

 Vice City is a representation of Miami, Florida.
</item 2>

<item 3>
Take-Two Interactive
Take-Two Interactive Software, Inc. is an American multinational publisher and distributor of video games and video game peripherals. Take-Two wholly owns
publishers Rockstar Games and 2K Games.

 The company's headquarters are in New York City, with international headquarters in Windsor, United Kingdom.

 Development studio locations include San Diego, Vancouver, Toronto and Novato, California.

 Notable game series published by Take-Two include "Grand Theft Auto", "Civilization", "NBA 2K", "BioShock" and "Borderlands".

 As owner of 2K Games, Take-Two publishes its 2K Sports titles, and creates free-to-play mobile titles through Social Point.

 It also acted as the publisher of Bethesda Softworks's 2006 game, "".

 As of September 2017, it is the third largest publicly-traded game company (after Activision Blizzard and Electronic Arts) in the Americas and Europe.
</item 3>

<item 4>
Tender Loving Care (video game)
Tender Loving Care is an interactive movie originally released in 1998 by Aftermath Media.

 It is a psychological thriller starring Michael Esposito, Beth Tegarden, and John Hurt as Dr. Turner.

 It was written and directed by David Wheeler and produced by Rob Landeros, who also designed the interactive features.

 The game was originally produced with the intention of releasing the game under the Trilobyte label, but Landeros was fired from the company before it was
released.

 "Tender Loving Care" was later released under Landeros's new company, Aftermath Media, on CD-ROM, with the option for users to watch the movie as a
feature-length film as opposed to interacting with the game.

 In October 2012 the game was re-released under the Trilobyte Games label on the Apple iOS platform.

 the game is based on the 1984 novel of the same name by Andrew Neiderman
</item 4>

<item 5>
Rock Star (TV series)
Rock Star is a television series produced by Mark Burnett, David Goffin, and Lisa Hennessy in which aspiring singers from all around the world competed to
become the lead singer of a featured group.

 It debuted on CBS on July 11, 2005, to mediocre ratings.

 The show was hosted by television personality and commercial spokeswoman Brooke Burke and Jane's Addiction & Red Hot Chili Peppers lead guitarist Dave Navarro.

 In Australian band INXS chose J.D. Fortune as their new lead singer.

 For , the band Rock Star Supernova chose Lukas Rossi as the lead singer of their new supergroup.
</item 5>

<item 6>
Controversies surrounding Grand Theft Auto V
"Grand Theft Auto V" is an open world, action-adventure video game developed by Rockstar North and published by Rockstar Games.

 Upon its 17 September 2013 release on PlayStation 3 and Xbox 360, the game generated controversies related to its violence and depiction of women.

 A mission that requires players to use torture equipment in a hostage interrogation polarised reviewers, who noted its political commentary but felt that the
torture sequence was in poor taste.

 The mission also received criticism from politicians and anti-torture charity groups.

 The game became subject to widespread online debate over its portrayal of women, particularly in the wake of backlash against GameSpot journalist Carolyn Petit
after she claimed the game was misogynystic in her review.

 After Petit's review webpage received more than 20,000 largely negative comments, many journalists defended her right to an opinion and lamented the gaming
community's defensiveness towards criticism.

 Television personality Karen Gravano and actress Lindsay Lohan both filed lawsuits against Rockstar in allegation that characters in the game were based on
their likenesses.
</item 6>

<item 7>
Samurai Jack: The Shadow of Aku
Samurai Jack: The Shadow of Aku is an action-adventure video game released in 2004 by Adrenium Games and Published by Sega, in co-production with Warner Bros.

 Interactive Entertainment and Cartoon Network Interactive and based on the "Samurai Jack" animated television series on Cartoon Network.

 The series' original voice actors, including Phil LaMarr, Mako Iwamatsu, Jeff Bennett, John DiMaggio, and Jennifer Hale, reprised their respective roles for
the game.

 An Xbox version of the game was planned, but never released, even though it received "mixed" reviews according to the review aggregation website Metacritic.
</item 7>

<item 8>
Red Dead Redemption
Red Dead Redemption is a Western action-adventure video game developed by Rockstar San Diego and published by Rockstar Games.

 It was released for PlayStation 3 and Xbox 360 consoles in May 2010.

 It is the second title in the "Red Dead" franchise, after 2004's "Red Dead Revolver".

 The game, set during the decline of the American Frontier in the year 1911, follows John Marston, a former outlaw whose wife and son are taken hostage by the
government in ransom for his services as a hired gun.

 Having no other choice, Marston sets out to bring the three members of his former gang to justice.
</item 8>

<item 9>
Robocalypse
Robocalypse is a real-time strategy video game developed and published by Vogster Entertainment for the Nintendo DS handheld video game console.

 It has only been released in North America.

 It was created by Jay Lender and Micah Wright, former writers for "The Angry Beavers", "SpongeBob SquarePants", and "Phineas and Ferb".
</item 9>

<item 10>
Red Dead
Red Dead is a series of western action-adventure video games developed by Rockstar San Diego and published by Rockstar Games.

 The first game, titled "Red Dead Revolver", was originally released for the PlayStation 2 and Xbox in May 2004.

 The second game, "Red Dead Redemption", was released for the PlayStation 3 and Xbox 360 in May 2010 to wide critical acclaim, and is considered one of the
greatest games of all time.

 The third entry in the series, "Red Dead Redemption II", is scheduled for release in Q2 2018 for PlayStation 4 and Xbox One.
</item 10>

<item 11>
Red Dead Redemption II
Red Dead Redemption II is an upcoming western action-adventure video game developed and published by Rockstar Games for release on PlayStation 4 and Xbox One in
Q2 2018.

 The game is a prequel to the 2010 title "Red Dead Redemption" and will be the third entry in the "Red Dead" series.

 It follows outlaw Arthur Morgan, a member of the Dutch van der Linde gang.
</item 11>

<item 12>
Development of Grand Theft Auto V
An approximately 1,000-person team developed "Grand Theft Auto V", an action-adventure video game, over several years.

 Rockstar Games released "Grand Theft Auto V" on 17 September 2013 for PlayStation 3 and Xbox 360, on 18 November 2014 for PlayStation 4 and Xbox One, and on 14
April 2015 for Microsoft Windows, as the fifteenth entry in the "Grand Theft Auto" series.

 Development began soon after "Grand Theft Auto IV"' s release and was led by Rockstar North's core 360-person team, who collaborated with several other
international Rockstar Games studios.

 The team considered the game a spiritual successor to many of their previous projects like "Red Dead Redemption" and "Max Payne 3".

 After its unexpected announcement in 2011, the game was fervently promoted with press showings, cinematic trailers, viral marketing strategies and special
editions. Its release date, though subject to several delays, was widely anticipated.
</item 12>

<item 13>
3:10 to Yuma (2007 film)
3:10 to Yuma is a 2007 American Western film directed by James Mangold and produced by Cathy Konrad, and starring Russell Crowe and Christian Bale in the lead
roles, with supporting performances by Peter Fonda, Gretchen Mol, Ben Foster, Dallas Roberts, Alan Tudyk, Vinessa Shaw, and Logan Lerman.

 It is about a drought-impoverished rancher (Bale) who takes on the dangerous job of taking a notorious outlaw (Crowe) to justice.

 It is a remake of the , making it the second adaptation of Elmore Leonard's short story "Three-Ten to Yuma".

 Filming took place in various locations in New Mexico.

 "3:10 to Yuma" opened September 7, 2007, in the United States and received positive reviews from critics.
</item 13>

<item 14>
List of Grand Theft Auto V characters
Rockstar North's 2013 open world action-adventure video game "Grand Theft Auto V", published by Rockstar Games, deals with a trio of criminals and their efforts
to commit heists while under pressure from a corrupt government agency.

 The game's use of three lead protagonists is a break from series tradition.

 Three days after its release, "Grand Theft Auto V" had earned more than US $1 billion in sales, making it the fastest selling video game in history.

 Additionally, "Grand Theft Auto V" was voted Game of the Year from several gaming publications.

 The game's characters were created by writers Dan Houser and Rupert Humphries.

 The use of multiple lead protagonists, as well as the cast in general, has received generally positive reviews from gaming magazines and websites.
</item 14>

<item 15>
Rockstar’s Red Dead series began with 2004’s Revolver, continued with 2010’s acclaimed Redemption, and was set to add 2018 prequel Redemption II, starring
Arthur Morgan. Grand Theft Auto V, developed by roughly 1,000 people, launched across consoles and PC from 2013–15; its three-protagonist heist story earned
acclaim, record-breaking sales, and awards, but drew criticism over violence, torture, women’s portrayal, and alleged
</item 15>

<item 16>
Controversies surrounding Grand Theft Auto V
Target's Australian division pulled the game from their 300 stores following a Change.org petition that claimed the game "encourages players to commit sexual
violence and kill women", despite the petition being criticised as misleading and portrayals of sexual violence in games already illegal in Australia.
</item 16>

<item 17>
Red Dead Revolver
Red Dead Revolver is a 2004 western action-adventure third-person shooter video game developed by Rockstar San Diego, published by Rockstar Games and
distributed by Take-Two Interactive for the PlayStation 2 and Xbox.

 It is the first game in the "Red Dead" series.
</item 17>

<item 18>
Tyler Bunch
Tyler T. Bunch (born February 10, 1970) is an American puppeteer, puppet designer, director, and actor.

 In addition to his work for the Jim Henson Company, Bunch has created and performed puppets for PBS, Nickelodeon and Disney's The Muppets Studio.

 He has acted in a few Off Broadway productions and has made appearances on American television shows such as "", "Person of Interest" and "" and video games
such as "Grand Theft Auto V", "Red Dead Redemption", "" and "Red Dead Revolver".

 Currently, he is directing the PBS children's television series "SeeMore's Playhouse".

 He is also currently scheduled to be one of the puppeteers for the musical stage adaptation of "Emmet Otter's Jug-Band Christmas".

 He resides in Stratford, Connecticut.
</item 18>

<item 19>
SpongeBob SquarePants: Battle for Bikini Bottom
SpongeBob SquarePants: Battle for Bikini Bottom is a 2003 video game based on the animated series of the same name, developed by Heavy Iron Studios, AWE Games,
and Vicarious Visions, and published by THQ.

 The game was released for the PlayStation 2, Game Boy Advance (GBA), Xbox, and Nintendo GameCube consoles as well as a port for Microsoft Windows.

 The Microsoft Windows version of the game is a point-and-click adventure game, whereas the 6th generation platforms received a 3D platformer.

 The Game Boy Advance version received a 2D platformer.

 All versions of the game feature an original storyline, in which the player attempts to defend Bikini Bottom from an invasion of robots created by Plankton
with a machine called the Duplicatotron 3000, playing as SpongeBob in all versions, as well as Patrick and Sandy in the console versions.

 The game was released on October 31, 2003, in North America and in Europe on November 28, 2003.
</item 19>

<item 20>
List of accolades received by Grand Theft Auto V
"Grand Theft Auto V" is an open world, action-adventure video game developed by Rockstar North and published by Rockstar Games.

 Players freely roam the fictional state of San Andreas (based on Southern California), composed of open countryside and the fictional city of Los Santos (based
on Los Angeles).

 The game was first announced on 25 October 2011, and was widely anticipated.

 At the 2012 Spike Video Game Awards (now the VGX), it was awarded Most Anticipated Game.

 It was released on 17 September 2013 for the PlayStation 3 and Xbox 360, on 18 November 2014 for the PlayStation 4 and Xbox One, and on 14 April 2015 for
Microsoft Windows.

 Review aggregator, Metacritic, assigned the game a normalised score of 97 out of 100, indicating "universal acclaim", based on 50 reviews for the PlayStation 3
version, 58 reviews for the Xbox 360 version, 66 reviews for the PlayStation 4 version and 14 reviews for the Xbox One version.
</item 20>
=== END ITEM id=24eb61f877dedd08 ===

=== ITEM id=afe5262342ecc9cf ===
Gold sentences and facts:
Sentence 0: Carly Gullickson (born November 26, 1986) is a former American professional tennis player.
  Fact 0.0: Carly Gullickson was born on November 26, 1986.
  Fact 0.1: Carly Gullickson is a former American professional tennis player.
Sentence 1: Francesca Schiavone (] ; born 23 June 1980 in Milan) is an Italian tennis player who turned professional in 1998.
  Fact 1.0: Francesca Schiavone was born on 23 June 1980 in Milan.
  Fact 1.1: Francesca Schiavone is an Italian tennis player.
  Fact 1.2: Francesca Schiavone turned professional in 1998.

Retrieved items:
<item 1>
Evonne Goolagong career statistics
This is a list of the main career statistics of Australian former tennis player Evonne Goolagong.

 During her career, which lasted from 1967 to 1983, Goolagong won seven singles titles at a Grand Slam event and was a runner-up on 11 occasions.

 In addition she won five Grand Slam doubles titles, partnering Margaret Court, Peggy Michel and Helen Gourlay, as well as one mixed doubles title with Kim
Warwick.

 In total she won 82 singles titles, 46 doubles titles and 4 mixed doubles titles.

 She achieved a No. 1 singles ranking for a two-week period in April–May 1976 although this was only officially recognized in 2007.

 She was a member of the Australian Federation Cup teams that won the cup in 1971, 1973 and 1974.
</item 1>

<item 2>
2010 Australian Open – Mixed Doubles
Sania Mirza and Mahesh Bhupathi were the defending champions.

 They accepted the invitation for the tournament, but withdrew before their match against Carly Gullickson and Bernard Tomic and were replaced by Akgul
Amanmuradova and Rik de Voest.
</item 2>

<item 3>
2009 Hansol Korea Open – Doubles
Chuang Chia-jung and Hsieh Su-wei were the defending champion, but Hsieh chose not to participate that year.

 Chuang partnered with Yan Zi, but they lost in the semifinals against Chan Yung-jan and Abigail Spears.

Chan Yung-jan and Abigail Spears won in the final 6–3, 6–4 against Carly Gullickson and Nicole Kriz.
</item 3>

<item 4>
2007 Kremlin Cup – Women's Doubles
Květa Peschke and Francesca Schiavone were the defending champions, but Schiavone chose not to participate, and only Peschke competed that year.
</item 4>

<item 5>
2006 Generali Ladies Linz – Doubles
Gisela Dulko and Květa Peschke were the defending champions, but competed this year with different partners.

 Dulko teamed up with Michaëlla Krajicek and lost in first round to Eleni Daniilidou and Jasmin Wöhr, while Peschke teamed up with Francesca Schiavone and had
to withdrew in their semifinal match (against Corina Morariu and Katarina Srebotnik) as Schiavone had her right knee injured.
</item 5>

<item 6>
2015 Apia International Sydney – Women's Doubles
Tímea Babos and Lucie Šafářová were the defending champions, but chose not to participate together.

 Babos played alongside Kristina Mladenovic, but lost in the semifinals to Raquel Kops-Jones and Abigail Spears.

 Šafářová teamed up with Belinda Bencic, but lost in the first round to Kimiko Date-Krumm and Karolína Plíšková.

<br>
</item 6>

<item 7>
Nicole Strausak
Nicole Strausak (born October 21, 1971) is a Swiss curler who retired from competitive curling in March 2005.

 Amongst other awards, she received a World Junior Silver medal in 1991, a European Silver medal in 1993 and a World Silver medal in 2000.

 In 1999, at the European Curling Championships in Chamonix, as well as receiving a Bronze medal, she was awarded the Fair Play & Friendly Award by her fellow
athletes for her conduct and attitude, on and off the ice.
</item 7>

<item 8>
2005 Challenge Bell – Doubles
Carly Gullickson and María Emilia Salerni were the defending champions, but Gullickson decided not to participate this year.

 Salerni partnered with Marion Bartoli, but withdrew from their semifinal match against Līga Dekmeijere and Ashley Harkleroad.
</item 8>

<item 9>
2014 Rogers Cup – Women's Doubles
Jelena Janković and Katarina Srebotnik were the defending champions, but they chose not to compete together.

 Janković played alongside Klára Koukalová, but lost in the second round to Michaëlla Krajicek and Barbora Záhlavová-Strýcová.

 Srebotnik teamed up with Květa Peschke, but lost in the second round to Chan Hao-ching and Chan Yung-jan.

<br>
</item 9>

<item 10>
2010 US Open – Mixed Doubles
Carly Gullickson and Travis Parrott were the defending champions, but lost in the first round to Gisela Dulko and Pablo Cuevas 2–6, 4–6.
</item 10>

<item 11>
1999 Italian Open – Women's Doubles
The 1999 Italian Open – Doubles was the doubles event of the fifty-fifth edition of the tennis tournament played at Rome, Italy, the most prestigious tennis
tournament in Southern Europe.

 It was the fifth WTA Tier I tournament of the year, and part of the European claycourt season.

 Virginia Ruano Pascual and Paola Suárez were the defending champions, but lost to Martina Hingis and Anna Kournikova in the quarterfinals.
</item 11>

<item 12>
2017 Apia International Sydney – Women's Doubles
Martina Hingis and Sania Mirza were the defending champions, but chose not to participate together this year.

 Hingis played alongside Coco Vandeweghe, but lost in the quarterfinals to Tímea Babos and Anastasia Pavlyuchenkova.

 Mirza teamed up with Barbora Strýcová, but lost in the final to Babos and Pavlyuchenkova, 4–6, 4–6.
</item 12>

<item 13>
Francesca Schiavone
Francesca Schiavone (] ; born 23 June 1980 in Milan) is an Italian tennis player who turned professional in 1998.

 She won the 2010 French Open singles title, becoming the first Italian woman to win a Grand Slam event in singles.

 She was also runner-up at the 2011 French Open.

 Her career high ranking is world No. 4, achieved on 31 January 2011.

 To date, Schiavone is the last one handed-backhand player to win a Grand Slam title on the women's tour.
</item 13>

<item 14>
2010 Toray Pan Pacific Open – Doubles
Alisa Kleybanova and Francesca Schiavone were the defending champions.

 Both were present, but competed with different partners.Kleybanova competed with Hsieh Su-wei, but lost in the first round to Benešová and Záhlavová-Strýcová,
while Schiavone competed with Tathiana Garbin, however withdrew before their quarterfinal match against Lisa Raymond and Rennae Stubbs.
</item 14>

<item 15>
2006 Qatar Ladies Open – Doubles
Alicia Molik and Francesca Schiavone were the defending champions, but Molik did not compete this year.

 Schiavone teamed up with Květa Peschke and lost in querterfinals to Elena Likhovtseva and Vera Zvonareva.
</item 15>

<item 16>
Carly Gullickson
Carly Gullickson (born November 26, 1986) is a former American professional tennis player.
</item 16>

<item 17>
Clarisa Fernández
Clarisa Fernández (born 28 August 1981) is a retired Argentine tennis player who is best known for her semi-final appearance at the 2002 French Open, the first
Argentine since Sabatini in 1992 to reach that stage.

 Fernández was ranked 87th in the world at the time of her shocking result.

 She defeated, in order: (Q) Lubomira Bacheva, Jelena Kostanić, Kim Clijsters, (13) Elena Dementieva, Paola Suárez, before losing to second-seeded Venus
Williams in straight sets.
</item 17>

<item 18>
Andrea Hlaváčková
Andrea Hlaváčková (] ; born 10 August 1986) is a professional tennis player from the Czech Republic.

 Her highest singles ranking is world No. 58, which she reached in September 2012, and her highest doubles ranking is No. 3, reached on 22 October 2012.

 In her career, Hlaváčková has won 22 WTA doubles titles, as well as 19 ITF doubles and eight ITF singles titles.

 She has won two Grand Slam doubles titles, the 2011 French Open and the 2013 US Open, both times partnered with Lucie Hradecká.

 The pair are also the 2012 Olympic silver medallists.

 Hlaváčková was part of the winning Czech team in Fed Cup 2012 and also won the mixed doubles title at the 2013 US Open paired with Max Mirnyi.
</item 18>

<item 19>
Pam Teeguarden
Pam Teeguarden (born April 17, 1951) is a former American professional tennis player in the 1970s and 1980s, ranked in the top 20 from 1970–1975, according to
"John Dolan's Women's Tennis Ultimate Guide", prior to computer rankings.

 She won two Grand Slam Doubles Titles and was a quarter finalist in singles at the U.S. Open and The French Open.

 Her father Jerry, a well known coach, helped Margaret Court win the coveted Grand Slam (all four Grand Slam titles in one year) in 1970 and Virginia Wade to
her 1977 Wimbledon triumph.

 Teeguarden was voted the "Most Watchable Player" based on play and appearance by a group of Madison Avenue advertising executives or "Mad Men" while playing at
the US Open.

 Teeguarden played in 19 consecutive US Opens, holding the record until Chris Evert played in 20.

 She wore the first all black outfit in the history of tennis in 1975 at The Bridgestone Doubles Championships in Tokyo, starting a trend that is still popular
today.
</item 19>

<item 20>
Samantha Stosur career statistics
This is a list of the main career statistics of professional Australian tennis player, Samantha Stosur.

 To date, Stosur has won eight WTA singles titles including one Grand Slam singles title at the 2011 US Open.

 She was also the runner-up at the 2010 French Open and a semi-finalist at the 2010 and 2011 WTA Tour Championships.

 Stosur has also enjoyed a successful doubles career, in which she has held the World No. 1 ranking and won twenty-four WTA doubles titles including two grand
slam women's doubles titles at the 2005 US Open and 2006 French Open and two year-ending championships at the 2005 and 2006 WTA Tour Championships.
</item 20>
=== END ITEM id=afe5262342ecc9cf ===

=== ITEM id=82dd173661be732c ===
Gold sentences and facts:
Sentence 0: The term `` spirit '' in reference to alcohol stems from Middle Eastern alchemy . These alchemists were more concerned with medical elixirs than with transmuting lead into gold . The vapor given off and collected during an alchemical process ( as with distillation of alcohol ) was called a spirit of the original material .
  Fact 0.0: The term spirit used for alcohol stems from Middle Eastern alchemy.
  Fact 0.1: Middle Eastern alchemists were more concerned with medical elixirs than with transmuting lead into gold.
  Fact 0.2: The vapor given off and collected during an alchemical process was called a spirit of the original material.
  Fact 0.3: Distillation of alcohol is an example of such an alchemical process.

Retrieved items:
<item 1>
Distilled beverage
slivovitz 80 % -- 20 ° C ( 68 ° F ) 90 % or more -- 17 ° C ( 63 ° F ) -- neutral grain spirit Serving ( edit ) See also : Bartending terminology A row of
alcoholic beverages -- in this case , spirits -- in a bar Distilled beverages can be served : Neat -- at room temperature without any additional ingredient ( s
) Up -- shaken or stirred with ice , strained , and served in a stemmed glass . Down -- shaken or stirred with ice , strained , and served in a rocks glass . On
the rocks -- over ice cubes Blended or frozen -- blended with ice With a simple mixer , such as club soda , tonic water , juice , or cola As an ingredient of a
cocktail As an ingredient of a shooter With water With water poured over sugar ( as with absinthe ) Alcohol consumption by country ( edit ) Main article : List
of countries by alcohol consumption The World Health Organization measures and publishes alcohol consumption patterns in different countries . The WHO measures
alcohol consumed by persons 15 years of age or older and reports it on the basis of liters of pure alcohol consumed per capita in a given year in a country .
</item 1>

<item 2>
Distilled beverage
November 2013 . Retrieved 9 May 2015 . Jump up ^ Schuckit , MA ( 27 November 2014 ) . `` Recognition and management of withdrawal delirium ( delirium tremens )
'' . The New England Journal of Medicine . 371 ( 22 ) : 2109 -- 13 . doi : 10.1056 / NEJMra1407298 . PMID 25427113 . Jump up ^ Alcohol and Heart Health American
Heart Association Jump up ^ Centers for Disease Control and Prevention . `` General Information on Alcohol Use and Health '' . Retrieved 26 June 2008 . Jump up
^ American Heart Association . `` Alcohol , Wine and Cardiovascular Disease '' . Retrieved 26 June 2008 . Bibliography ( edit ) Blue , Anthony Dias ( 2004 ) .
The Complete Book of Spirits : A Guide to Their History , Production , and Enjoyment . New York : HarperCollins Publishers . ISBN 0 - 06 - 054218 - 7 . Forbes ,
Robert ( 1997 ) .
</item 2>

<item 3>
Distilled beverage
Thus began the `` national '' drinks of Europe : jenever ( Belgium and the Netherlands ) , gin ( England ) , Schnaps ( Germany ) , grappa ( Italy ) , borovička
( Slovakia ) , horilka ( Ukraine ) , akvavit / snaps ( Scandinavia ) , vodka ( Poland and Russia ) , ouzo ( Greece ) , rakia ( the Balkans ) , and poitín (
Ireland ) . The actual names emerged only in the 16th century , but the drinks were well known prior to then . Government regulation ( edit ) It is legal to
distill beverage alcohol as a hobby for personal use in some countries , including New Zealand and the Netherlands . In the United States , it is illegal to
distill beverage alcohol without a license . In some parts of the U.S. , it is also illegal to sell a still without a license . However , all states allow
unlicensed individuals to make their own beer , and some also allow unlicensed individuals to make their own wine ( although making beer and wine is also
prohibited in some local jurisdictions ) .
</item 3>

<item 4>
Distilled beverage
Distilled beverages generally have an alcohol concentration higher than 30 % . Beer and wine , which are not distilled beverages , are limited to a maximum
alcohol content of about 20 % ABV , as most yeasts can not reproduce when the concentration of alcohol is above this level ; as a consequence , fermentation
ceases at that point . Etymology ( edit ) The origin of `` liquor '' and its close relative `` liquid '' was the Latin verb liquere , meaning `` to be fluid ''
. According to the Oxford English Dictionary , an early use of the word in the English language , meaning simply `` a liquid '' , can be dated to 1225 . The
first use the OED mentions of its meaning `` a liquid for drinking '' occurred in the 14th century . Its use as a term for `` an intoxicating alcoholic drink ''
appeared in the 16th century . The term `` spirit '' in reference to alcohol stems from Middle Eastern alchemy . These alchemists were more concerned with
medical elixirs than with transmuting lead into gold . The vapor given off and collected during an alchemical process ( as with distillation of alcohol ) was
called a spirit of the original material .
</item 4>

<item 5>
Distilled beverage
Distilled beverage - wikipedia Distilled beverage Jump to : navigation , search `` Liquor '' redirects here . For sweetened and flavored alcoholic beverages ,
see Liqueur . For the novel series , see Liquor ( novel series ) . An old whiskey still A display of various distilled beverages in a supermarket Some single -
drink distilled beverage bottles available in Germany A distilled beverage , spirit , liquor , hard liquor or hard alcohol is an alcoholic beverage produced by
distillation of liquid drinks made with grains , fruit , or vegetables that have already gone through alcoholic fermentation . The distillation process purifies
the liquid and removes diluting components like water , for the purpose of increasing its proportion of alcohol content ( commonly expressed as alcohol by
volume , ABV ) . As distilled beverages contain significantly more alcohol , they are considered `` harder '' -- in North America , the term hard liquor is used
to distinguish distilled beverages from undistilled ones . As examples , this term does not include beverages such as beer , wine , mead , sake , or cider , as
they are fermented but not distilled . These all have a relatively low alcohol content , typically less than 15 % .
</item 5>

<item 6>
Distilled beverage
Health effects ( edit ) Short - term effects ( edit ) Main article : Short - term effects of alcohol This section does not cite any sources . Please help
improve this section by adding citations to reliable sources . Unsourced material may be challenged and removed . ( January 2016 ) ( Learn how and when to
remove this template message ) Distilled spirits contain ethyl alcohol , the same chemical that is present in beer and wine and as such , spirit consumption has
short - term psychological and physiological effects on the user . Different concentrations of alcohol in the human body have different effects on a person .
The effects of alcohol depend on the amount an individual has drunk , the percentage of alcohol in the spirits and the timespan that the consumption took place
, the amount of food eaten and whether an individual has taken other prescription , over-the - counter or street drugs , among other factors . Drinking enough
to cause a blood alcohol concentration ( BAC ) of 0.03 % - 0.12 % typically causes an overall improvement in mood and possible euphoria , increased self -
confidence , and sociability , decreased anxiety , a flushed , red appearance in the face and impaired judgment and fine muscle coordination .
</item 6>

<item 7>
Distilled beverage
Retrieved 2016 - 07 - 10 . The earliest possible period seems to be the Eastern Han dynasty ... the most likely period for the beginning of true distillation of
spirits for drinking in China is during the Jin and Southern Song dynasties Jump up ^ Taylor , F. Sherwood ( 1945 ) . `` The Evolution of the Still '' . Annals
of Science . 5 ( 3 ) : 186 . doi : 10.1080 / 00033794500201451 . ISSN 0003 - 3790 . ^ Jump up to : Ahmad Y. al - Hassan ( 2001 ) , Science and Technology in
Islam : Technology and applied sciences , pages 65 - 69 , UNESCO Jump up ^ Hassan , Ahmad Y. `` Alcohol and the Distillation of Wine in Arabic Sources '' .
History of Science and Technology in Islam . Retrieved 2014 - 04 - 19 . Jump up ^ The Economist : `` Liquid fire - The Arabs discovered how to distil alcohol .
</item 7>

<item 8>
Distilled beverage
These all have a relatively low alcohol content , typically less than 15 % . Brandy is a spirit produced by the distillation of wine , and has an ABV of over 35
% . Other examples of distilled beverages include vodka , baijiu , gin , rum , tequila , mezcal , and whisky . ( Also see list of alcoholic drinks , and liquors
by national origin . ) Contents ( hide ) 1 Nomenclature 2 Etymology 3 History of distillation 3.1 Precursors 3.2 True distillation 3.3 Government regulation 3.4
Microdistilling 4 Flammability 5 Serving 6 Alcohol consumption by country 7 Health effects 7.1 Short - term effects 7.2 Long - term effects 8 See also 9
References 10 Bibliography 11 External links Nomenclature ( edit ) The term spirit refers to a distilled beverage that contains no added sugar and has at least
20 % alcohol by volume ( ABV ) . Distilled beverages bottled with added sugar and added flavorings , such as Grand Marnier , Frangelico , and American schnapps
, are known instead as liqueurs .
</item 8>

<item 9>
Distilled beverage
Jump up ^ The Economist : `` Liquid fire - The Arabs discovered how to distil alcohol . They still do it best , say some '' December 18 , 2003 Jump up ^ Forbes
, Robert James ( 1970 ) . A short history of the art of distillation : from the beginnings up to the death of Cellier Blumenthal . BRILL . pp. 57 , 89 . ISBN
978 - 90 - 04 - 00617 - 1 . Retrieved 29 June 2010 . Jump up ^ Sarton , George ( 1975 ) . Introduction to the history of science . R.E. Krieger Pub. Co. p. 145
. Jump up ^ Holmyard , Eric John ( 1990 ) . Alchemy . Courier Dover Publications . p. 53 . Jump up ^ graf-von-katzenelnbogen.com , see entry at Trinkglas . Jump
up ^ `` Flash Point and Fire Point '' . Archived from the original on December 14 , 2010 . Retrieved March 6 , 2011 .
</item 9>

<item 10>
Distilled beverage
History of distillation ( edit ) Main article : Distillation Precursors ( edit ) Distillation equipment used by the 3rd century alchemist Zosimos of Panopolis ,
from the Byzantine Greek manuscript Parisinus graces . Distillation was known in the ancient Indian subcontinent , evident from baked clay retorts and receivers
found at Taxila and Charsadda in modern Pakistan , dating back to the early centuries of the Christian era . These `` Gandhara stills '' were only capable of
producing very weak liquor , as there was no efficient means of collecting the vapors at low heat . The Chinese may have independently developed the process in
the early centuries after Christ , during the Eastern Han dynasty . Distilled water was described in the 2nd century AD by Alexander of Aphrodisias . Alchemists
in Roman Egypt were using a distillation alembic or still device in the 3rd century . Freeze distillation involves freezing the alcoholic beverage and then
removing the ice . The freezing technique had limitations in geography and implementation limiting how widely this method was put to use .
</item 10>

<item 11>
Distilled beverage
Vodka Liqueurs and infused distilled drinks by ingredients Almond Amaretto Crème de Noyaux Anise Absinthe Arak Hierbas Herbs de Majorca Ouzo Pastis Rakı Sambuca
Blackthorn shrub Patxaran Chocolate Chocolate liqueur Cinnamon Tentura Cloudberry Lakka Coconut Malibu Coffee Kahlúa Tia Maria Egg Advocaat Hazelnut Frangelico
Herbs Aquavit Bénédictine Brennivín Crème de menthe Metaxa Honey Bärenjäger Drambuie Glayva Krupnik Juniper Gin Jenever Orange Campari Cedratine Curaçao Triple
sec Peppers Pertsivka Star anise Sassolino Sugarcane / molasses Charanda Various fruits Crème de banane Crème de cassis Limoncello Schnapps Sloe gin Portals
Liquor Beer Drink Wine WikiProjects Beer Spirits Wine GND : 4182358 - 8 NDL : 00575038 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Distilled_beverage&oldid=834146170 '' Categories : Distilled drinks Alcohol Distillation Indian inventions
</item 11>

<item 12>
Thanksgiving dinner
Spirits or cocktails sometimes may be served before the main meal . On the dinner table , unfermented apple cider ( still or sparkling ) or wine are often
served . Pitchers of sweet tea can often be found on Southern tables . Beaujolais nouveau is sometimes served , and the beverage has been marketed as a
Thanksgiving drink since the producers of the wine ( which is made available only for a short window each year ) set the annual release date to be one week
before Thanksgiving beginning in 1985 . See also ( edit ) List of dining events References ( edit ) Wikimedia Commons has media related to Thanksgiving dinner .
Jump up ^ History.com Staff ( 2009 ) , `` History of Thanksgiving '' , History , A + E Networks , archived from the original on January 21 , 2018 , retrieved
November 12 , 2017 Jump up ^ Sifton , Sam ( November 15 , 2016 ) , `` The American Thanksgiving '' , New York Times , retrieved November 12 , 2017 Jump up ^
Dickson , James G. ( 1992 ) . The Wild Turkey : Biology and Management . National Wild Turkey Federation .
</item 12>

<item 13>
Distilled beverage
Microdistilling ( edit ) Microdistilling ( also known as craft distilling ) began to re-emerge as a trend in the United States following the microbrewing and
craft beer movement in the last decades of the 20th century . In contrast , large - scale distillation facilities were never as dominant in Scotland , so the
tradition of small - scale distillation was never really lost in the Scotch whisky market . Flammability ( edit ) These flaming cocktails illustrate that a
distilled beverage will readily catch fire and burn . See also : Alcohol proof , Flash point , and Fire point Liquor that contains 40 % ABV ( 80 US proof ) will
catch fire if heated to about 26 ° C ( 79 ° F ) and if an ignition source is applied to it . This temperature is called its flash point . The flash point of
pure alcohol is 16.6 ° C ( 61.9 ° F ) , less than average room temperature . The flammability of distilled beverages is applied in the cooking technique Flambé
.
</item 13>

<item 14>
Distilled beverage
A BAC of 0.09 % to 0.25 % causes lethargy , sedation , balance problems and blurred vision . A BAC from 0.18 % to 0.30 % causes profound confusion , impaired
speech ( e.g. , slurred speech ) , staggering , dizziness and vomiting . A BAC from 0.25 % to 0.40 % causes stupor , unconsciousness , anterograde amnesia ,
vomiting , and respiratory depression ( potentially life - threatening ) . Death may occur due to inhalation of vomit ( pulmonary aspiration ) while unconscious
. A BAC from 0.35 % to 0.80 % causes a coma ( unconsciousness ) , life - threatening respiratory depression and possibly fatal alcohol poisoning . As with all
alcoholic beverages , driving under the influence , operating an aircraft or heavy machinery increases the risk of an accident ; as such many countries have
penalties for drunk driving . Long - term effects ( edit ) See also : Long - term effects of alcohol consumption The main active ingredient of distilled spirits
is alcohol , and therefore , the health effects of alcohol apply to spirits .
</item 14>

<item 15>
Distilled beverage
Consult your doctor on the benefits and risks of consuming alcohol in moderation . '' See also ( edit ) Liquor portal Drink portal Absinthe Akvavit Aguardiente
Alcoholic beverage Arak Arrack Awamori Baijiu / Shōchū / Soju Brandy Borovička Cachaça Eau de vie Er guo tou Fenny Freeze distillation Gin ( and Jenever )
Horilka Liquor store List of beverages Mamajuana Mezcal Moonshine Neutral grain spirit Orujo Pálinka Pisco Poitín Rakı Rakia Rum Rượu đế Schnapps Slivovitz
Vodka Whisky Tsikoudia Tsipouro References ( edit ) Jump up ^ `` distilled spirit - alcoholic beverage '' . Encyclopædia Britannica . Jump up ^ E. Gildemeister
and Fr . Hoffman , translated by Edward Kremers ( 1913 ) . The Volatile Oils. 1 . New York : Wiley . p. 203 . Jump up ^ Bryan H. Bunch and Alexander Hellemans (
2004 ) . The History of Science and Technology .
</item 15>

<item 16>
Distilled beverage
The production method was written in code , suggesting that it was being kept secret . In 1437 , `` burned water '' ( brandy ) was mentioned in the records of
the County of Katzenelnbogen in Germany . It was served in a tall , narrow glass called a Goderulffe . Claims upon the origin of specific beverages are
controversial , often invoking national pride , but they are plausible after the 12th century AD , when Irish whiskey and German brandy became available . These
spirits would have had a much lower alcohol content ( about 40 % ABV ) than the alchemists ' pure distillations , and they were likely first thought of as
medicinal elixirs . Consumption of distilled beverages rose dramatically in Europe in and after the mid-14th century , when distilled liquors were commonly used
as remedies for the Black Death . Around 1400 , methods to distill spirits from wheat , barley , and rye beers , a cheaper option than grapes , were discovered
.
</item 16>

<item 17>
Distilled beverage
wine Madeira wine Marsala wine Port wine Sherry Vermouth Other fortified wines Distilled drinks by ingredients Fruit Apple Applejack Calvados Cashew apple Feni
Coconut Arrack Fig Boukha Grape Armagnac Brandy Cognac Pisco Plum Slivovitz Țuică Pomace Chacha Grappa Marc Orujo Tsikoudia Tsipouro Zivania Various fruits Eau
de vie Himbeergeist Kirschwasser Marillenschnaps Nalewka Pálinka Rakia Schnaps Cereals Barley Irish whiskey Japanese whisky Scotch whisky Maize Bourbon whiskey
Corn whiskey Tennessee whiskey Rice Awamori Cheongju Rice baijiu Shochu Soju Rye Korn Rye whiskey Starka Sorghum Baijiu ( Kaoliang wine ) Multiple grains
American whiskey Canadian whisky Other Agave Mezcal Tequila Buckwheat Buckwheat whisky Shochu Sugarcane or molasses Aguardiente Cachaça Clairin Guaro Rum Seco
Herrerano Tharra Various starches Akvavit Horilka Poitín Shochu Vodka Liqueurs and infused distilled drinks by ingredients Almond Amaretto Crème
</item 17>

<item 18>
Distilled beverage
Forbes , Robert ( 1997 ) . Short History of the Art of Distillation from the Beginnings up to the Death of Cellier Blumenthal . Brill Academic Publishers . ISBN
90 - 04 - 00617 - 6 . Multhauf , Robert ( 1993 ) . The Origins of Chemistry . Gordon & Breach Science Publishers . ISBN 2 - 88124 - 594 - 3 . External links (
edit ) Wikimedia Commons has media related to Distilled beverages . History and Taxonomy of Distilled Spirits ( hide ) Alcoholic drinks History and production
History of alcohol History of alcoholic beverages History of beer History of wine History of Bordeaux wine History of Champagne History of Chianti History of
French wine History of Portuguese wine History of Rioja wine History of Sherry History of South African wine Production Alcohol industry Brewing Distillation
Drinking establishments Fermentation Winemaking Alcoholic drinks Fermented drink Beer Cider Mead Rice wine Sake Wine Other fermented drinks Distilled drink
Brandy Gin Liqueur Rum Tequila Vodka Whisky Other distilled drinks Fortified wine Madeira wine Marsala wine Port wine Sherry Vermouth Other fortified wines
Distilled drinks by
</item 18>

<item 19>
Distilled beverage
The History of Science and Technology . Houghton Mifflin Harcourt . p. 88 . ISBN 0 - 618 - 22123 - 9 . Jump up ^ Marcelin Berthelot Collection des anciens
alchimistes grecs ( 3 vol. , Paris , 1887 -- 1888 , p. 161 ) ^ Jump up to : Irfan Habib ( 2011 ) , Economic History of Medieval India , 1200 - 1500 , page 55 ,
Pearson Education ^ Jump up to : Haw , Stephen G. ( 2006 ) . `` Wine , women and poison '' . Marco Polo in China . Routledge . pp. 147 -- 148 . ISBN 978 - 1 -
134 - 27542 - 7 . Retrieved 2016 - 07 - 10 .
</item 19>

<item 20>
Distilled beverage
The freezing technique had limitations in geography and implementation limiting how widely this method was put to use . True distillation ( edit ) An
illustration of brewing and distilling industry methods in England , 1858 The medieval Arabs used the distillation process extensively , and there is evidence
that they distilled alcohol . Al - Kindi unambiguously described the distillation of wine in the 9th century . The process later spread to Italy , where later
evidence of the distillation of alcohol comes from the School of Salerno in southern Italy during the 12th century . In China , archaeological evidence
indicates that the true distillation of alcohol began during the 12th century Jin or Southern Song dynasties . A still has been found at an archaeological site
in Qinglong , Hebei , dating to the 12th century . In India , the true distillation of alcohol was introduced from the Middle East , and was in wide use in the
Delhi Sultanate by the 14th century . Fractional distillation was developed by Taddeo Alderotti in the 13th century . The production method was written in code
, suggesting that it was being kept secret .
</item 20>
=== END ITEM id=82dd173661be732c ===

=== ITEM id=15108e669c5ed005 ===
Gold sentences and facts:
Sentence 0:  Cacareco's candidacy inspired the Rhinoceros Party of Canada, nominally led by the rhinoceros Cornelius the First.
  Fact 0.0: Cacareco's candidacy inspired the Rhinoceros Party of Canada.
  Fact 0.1: The Rhinoceros Party of Canada was nominally led by the rhinoceros Cornelius the First.
Sentence 1: The Rhinoceros Party (French: "Parti Rhinocéros") was a registered political party in Canada from the 1960s to the 1990s.
  Fact 1.0: The Rhinoceros Party's French name is 'Parti Rhinoceros'.
  Fact 1.1: The Rhinoceros Party was a registered political party in Canada.
  Fact 1.2: The Rhinoceros Party was a registered political party in Canada from the 1960s to the 1990s.

Retrieved items:
<item 1>
Pizza 73
Pizza 73 is a Canadian restaurant chain that offers a number of different styles of pizza, along with chicken wings.

 It has been operated by Pizza Pizza since 2007.

 Toronto-based Pizza Pizza had acquired the restaurant for a total of $CAN70.2 million.

 There are 89 locations throughout Western Canada, which include the provinces of British Columbia, Alberta, and Saskatchewan.

 The restaurant's name originates from its original phone number: 473–7373.

 Founded by David Tougas and Guy Goodwin in 1985, Pizza 73 is headquartered in Edmonton, Alberta, Canada.
</item 1>

<item 2>
Politics of Canada
The politics of Canada function within a framework of parliamentary democracy and a federal system of parliamentary government with strong democratic
traditions.

 Canada is a constitutional monarchy, in which the Monarch is head of state.

 The country has a multi-party system in which many of its legislative practices derive from the unwritten conventions of and precedents set by the United
Kingdom's Westminster Parliament.

 However, Canada has evolved variations: party discipline in Canada is stronger than in the United Kingdom and more parliamentary votes are considered motions
of confidence, which tends to diminish the role of non-Cabinet Members of Parliament, (MPs).

 Such members, in the government caucus, and junior or lower-profile members of opposition caucuses, are known as backbenchers. Backbenchers can, however, exert
their influence by sitting in parliamentary committees, like the Public Accounts Committee or the National-Defence Committee.
</item 2>

<item 3>
The Famines (band)
The Famines are a Canadian indie rock band formed in 2008 in Edmonton, Alberta, Canada now based in Montreal, Quebec, Canada.

 The two piece band uses a modern and minimalistic approach that draws comparison to mid 1970's protopunk and fuzzy garage rock.

The band name is meant to be a commentary on the continued feeling of emptiness and lacking in a society that is materially fulfilled.

 The band has two members, R. E. Biesinger on guitar and vocals, and Drew Demers on the drums.
</item 3>

<item 4>
Montreal Victorias
The Victoria Hockey Club of Montreal, Quebec, Canada was an early men's amateur ice hockey club.

 Its date of origin is ascribed to either 1874, 1877 or 1881, making it either the first or second organized ice hockey club after McGill University.

 The club played at its own rink, the Victoria Skating Rink in Montreal.

 The club was winners of the Stanley Cup in 1895 and held it except for a period in 1896 until 1899.

 The club remained amateur, splitting from the ranks of teams turned professional in 1908.

 The amateur hockey club was the first winner of the Allan Cup and continued in play until 1939 after its 65th season.

 The club often also fielded junior and intermediate teams.
</item 4>

<item 5>
Western Canada Miners
The Western Canada Miners (also known as just the Canada Miners) are a professional independent baseball team based in Yuma, Arizona, and representing western
Canada.

 They play in the developmental Arizona Winter League, a short-season instructional winter league affiliated with the North American League and they play their
home games at Desert Sun Stadium in Yuma, as well as the San Diego Surf Dawgs, Saskatchewan Silver Sox, Team Canada and Yuma Scorpions.

 The team uses the logo and uniforms of the now-defunct Mesa Miners team and are owned by Diamond Sports & Entertainment.
</item 5>

<item 6>
Revolutionary Communist Party of Canada
The Revolutionary Communist Party of Canada, or RCP Canada, is a revolutionary communist party oriented around Marxism-Leninism-Maoism.

 The creation of the organizational stage of the Party was adopted at what was called the "Revolutionary Communist Conference", which was held in Montreal,
Quebec in November 2000 by activists and former members of the labour union movements and youth organizations of the 1960s, 1970s and 1980s, who felt that the
revolutionary situation in Canada warranted the creation of a Party dedicated to a communist revolution.

 The party was initially called the Revolutionary Communist Party (Organizing Committees) (RCP(OC)).

 At this conference, participants adopted the Party's first Draft Programme.

 Because of the location of the conference, the majority of the founding members were French-speaking Quebecers, and the Party began an extensive effort to
reach out to the rest of Canada, starting with the Canadian Revolutionary Congress held in November 2006 in Toronto.

 It is not recognized as a political party by Elections Canada, because the party rejects what it calls the "bourgeois electoral system" and doesn't seek
recognition by the State.
</item 6>

<item 7>
Rhinoceros Party of Canada (1963–93)
The Rhinoceros Party (French: "Parti Rhinocéros") was a registered political party in Canada from the 1960s to the 1990s.

 Operating within the tradition of political satire, the Rhinoceros Party's basic credo, their so-called primal promise, was "a promise to keep none of our
promises".

 They then promised outlandishly impossible schemes designed to amuse and entertain the voting public.
</item 7>

<item 8>
Comedy in the Golden Age of Mexican cinema
Film became popular and well known in Mexico during “El Porfiriato” which represents the reign of Porfirio Díaz as dictator in Mexico.

 On August 6, 1896 the first films began to be released and were called/known as “Vistas”.

 In other words, views.

 At the time, the Catholic Church and the press were strongly opposed to the “vistas” because of the violence and women that was portrayed.

 They protested against them.

 Another important aspect was the projection of the Mexican Revolution to the public through film.

 It was a way for many to understand what was happening politically.

 Many agree that rather than the Mexican Revolution being a repression for the film industry, it was more of a motivator in the way it portrayed every battle
and struggle.

 With the positive energy that the Mexico’s film industries was receiving, it began to evolve into “El Cine Sonoro” which translates to the cinema of sound.

 This was the era in which sound was being added into the silent films.

 Sadly, it was not as successful as many directors and film maker though it would be.
</item 8>

<item 9>
The New Canada
The New Canada is a Canadian political literature book written by Reform Party of Canada founder and leader Preston Manning and published by Macmillan Canada.

 The book explains the personal, religious, and political life of Preston Manning and explains the roots and beliefs of the Reform Party.

 At the time of its publishing in 1992, Reform had become a popular populist conservative party in Western Canada after the mainstream Progressive Conservative
Party of Canada was collapsing in support and in 1991 decided to expand eastward into Ontario and the Maritimes.

 One year later the PC party collapsed in the 1993 federal election, allowing the Reform Party to make political history in Canada, deplacing the PCs as the
dominant conservative party in Canada.

 Reform, later renamed the Canadian Alliance, merged with the PC Party in 2003, to form a united right-wing alternative to the governing Liberal Party of
Canada, named the Conservative Party of Canada which has dropped many of the populist themes that the Reform Party had.
</item 9>

<item 10>
La Belle Province (restaurant)
La Belle Province (English: The Beautiful Province ) is a well-known fast food restaurant chain in the province of Quebec, Canada.

 It is also known as "LBP", "LB", "BP", "La Belle Pro", "Belle Pro", "La Belle" or "Labelle", as nicknames.

 Each location is independently franchised; some are open 24 hours a day.
</item 10>

<item 11>
Comedy in the Golden Age of Mexican cinema
Sadly, it was not as successful as many directors and film maker though it would be.

 Many failed to correctly synchronize the audio with the picture.

 Although to some extent it may have been unsuccessful, it is agreeable that it helped revolutionize film in Latin America.

 Mexico’s film industry takes its height post “El Cine Sonoro” to what is known as “The Golden Age”.

 Many film members consider this one of the most successful eras in the history of Mexican cinema.

 Many recognize the films of this era when they see black and white.

 It is also important to note that the films also portrayed social issues.

 Some of the most influential directors and actors are Emilio Fernández, Raul De Anda, Roberto B. Cervenna, Cantinflas, Vitola, Tin Tan, etc.

 The focus of this article will be on some of top grossing comedian actors of the time Cantinflas, Tin Tan, Clavillazo and others.
</item 11>

<item 12>
Aboriginal Peoples Party of Canada
The Aboriginal Peoples Party of Canada (APP) is a Canadian political party that was founded in 2005.

 The party was conceived by University of Lethbridge student Myron Wolf Child.

 It held its founding meeting on August 21, 2005, in St. Albert, Alberta.

 The APP was headed by interim leader Bill Montour, a former Chief of the Six Nations Reserve in Ontario.

 In October 2005, the party had 122 confirmed members, just less than half the number needed to register as an official party in Canada.

 In late October 2005, the APP sought to unite with the First Peoples National Party of Canada which also had fewer than the number of confirmed members needed
to become a registered political party.

 The First Peoples National Party of Canada became an eligible political party on December 6, 2005.

 Whether or not this was accomplished through a merger with the APP is unclear.

 If this is the case, the APP no longer exists, but, as one of the stipulations of a possible merger was that a name for the new party would be determined at
the party's first convention, it is possible that the name Aboriginal Peoples Party of Canada will come into usage again.
</item 12>

<item 13>
Canada under British rule
Canada first came under British rule with the Treaty of Paris (1763) which ceded New France, of which Canada was a part, to the British Empire.

 Gradually, other territories, colonies, and provinces that were part of British North America would be added to Canada.

 The Royal Proclamation of 1763 enlarged the colony of Canada under the name of the Province of Quebec, which with the Constitutional Act 1791 became known as
The Canadas.

 With the Act of Union 1840 Upper and Lower Canada were joined to become the United Province of Canada.

 Later, with Confederation in 1867, the British maritime colonies of New Brunswick and Nova Scotia were joined with the British colony of Canada to form the
Dominion of Canada, which was subsequently divided into four provinces, Ontario, Quebec, New Brunswick, and Nova Scotia.

 A number of other British colonies, such as Newfoundland and British Columbia, and large territories such as Rupert's Land initially remained outside of the
newly formed federation.

 Over time, the remaining colonies and territories within British North America came under the control of Canada until the current geographic extent of the
country was reached when Newfoundland and Labrador joined Canada in 1949.
</item 13>

<item 14>
Cacareco
Cacareco (1954-1962) was a female black rhinoceros exhibited in Brazilian zoos.

 She became famous as a candidate for the 1958 São Paulo city council elections with the intention of protesting against political corruption.

 Electoral officials did not accept Cacareco's candidacy, but she eventually won 100,000 votes, more than any other party in that same election (which was also
marked by rampant absenteeism).

 Today, the term "voto Cacareco" (Cacareco vote) is commonly used to describe protest votes in Brazil.

 Cacareco's candidacy inspired the Rhinoceros Party of Canada, nominally led by the rhinoceros Cornelius the First.
</item 14>

<item 15>
Cabécar language
The Cabécar language is an indigenous American language of the Chibchan language family which is spoken by the Cabécar people in Costa Rica.

 Specifically, it is spoken in the inland Turrialba Region of the Cartago Province.

 80% of speakers are monolingual; as of 2007, it is the only indigenous language in Costa Rica with monolingual adults.

 The language is also known by its dialect names Chirripó, Estrella, Telire, and Ujarrás.
</item 15>

<item 16>
Canadian National Exhibition Association Act
Canadian National Exhibition Association Act is a provincial statute first passed in 1983 and amended in 1999 to establish the governance and operation of the
Canadian National Exhibition.
</item 16>

<item 17>
2015 Pan American Games
The 2015 Pan American Games, officially the XVII Pan American Games and commonly known as the Toronto 2015 Pan-Am Games (French: "Jeux panaméricains de 2015 à
Toronto" ), were a major international multi-sport event celebrated in the tradition of the Pan American Games, as governed by Pan American Sports Organization
(PASO).

 The games were held from July 10 to 26, 2015 in Toronto, Ontario, Canada; preliminary rounds in certain events began on July 7, 2015.

 These were the third Pan American games hosted by Canada, and the first in the province of Ontario.

 The Games were held at venues in Toronto and seventeen other Golden Horseshoe communities.

 The Pan American Games and 2015 Parapan American Games were organized by the Toronto Organizing Committee for the 2015 Pan and Parapan American Games (TO2015).
</item 17>

<item 18>
Mabel May
Henrietta Mabel May (September 11, 1877 – October 8, 1971), was a Canadian artist in the early 20th century and an organizer of women artists.

 Based in Quebec early in her career, and later in her life, Vancouver, she was a well-known painter and member of multiple important Canadian artist groups,
including the Art Association of Montreal, the Beaver Hall Group and the Canadian Group of Painters.

 Her works have been displayed at the Canadian War Memorial, National Gallery, the Vancouver Art Gallery and many smaller galleries throughout Quebec.

 She has been commonly referred to as the “Emily Carr of Montreal” due to her interest in landscape and nature focused artwork.

 Her artwork was mostly influenced by her avid interest in French Impressionists.
</item 18>

<item 19>
Bullmoose
Bullmoose (aka Zach Dobbins) is a Canadian rock band formed in Elgin, Ontario in 1996.

 Three of the original members continue in the band, which today is based in Montreal.

 They include twin brothers Jeff Cowan (drums/vocals) and Seamus Cowan (bass/vocals) from Westport, Ontario and Eric Lawrance (guitar/vocals) from Delta,
Ontario, who launched the band when they attended school at Montreal.

 The band performs in the rock music genre, citing experimental influences of the late 1960s and early 1970s.
</item 19>

<item 20>
National Advancement Party of Canada
The National Advancement Party of Canada (French: "Parti de l'Essor National du Canada" ) is a minor federal political party in Canada.

 The party describes itself as for "advancement of the Canadian people and Canada".

 The party was formed in 2014 and registered with Elections Canada in 2015, initially under the name Democratic Advancement Party of Canada.

 The party is headquartered in Calgary, Alberta and led by writer Stephen Garvey.
</item 20>
=== END ITEM id=15108e669c5ed005 ===
