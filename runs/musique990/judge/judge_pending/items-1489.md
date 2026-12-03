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

This file has 2 items.

=== ITEM id=da1bd3304a15d8ac ===
Gold sentences and facts:
Sentence 0: Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
  Fact 0.0: Another common measurement of personal income is the mean household income.
  Fact 0.1: The mean household income is different from the median household income.
  Fact 0.2: The median household income divides all households in two halves.
  Fact 0.3: The mean income is the average income earned by American households.
  Fact 0.4: The mean income is calculated by dividing the income of all households by the number of all households.
  Fact 0.5: The mean income is usually more affected by the relatively unequal distribution of income, which tilts towards the top.
  Fact 0.6: As a result, the mean tends to be higher than the median income.
  Fact 0.7: Top earning households boost the mean income.
  Fact 0.8: Overall, the mean household income in the United States was $72,641 according to the US Census Bureau 2014 Annual Social and Economic Supplement.
Sentence 1: Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels (1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed (1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
  Fact 1.0: Aaron Spelling was born April 22, 1923.
  Fact 1.1: Aaron Spelling died June 23, 2006.
  Fact 1.2: Aaron Spelling was an American film and television producer.
  Fact 1.3: Aaron Spelling's works include the TV program Charlie's Angels (1976–81).
  Fact 1.4: Aaron Spelling's works include the TV program The Love Boat (1977–86).
  Fact 1.5: Aaron Spelling's works include the TV program Hart to Hart (1979–84).
  Fact 1.6: Aaron Spelling's works include the TV program Dynasty (1981–89).
  Fact 1.7: Aaron Spelling's works include the TV program Beverly Hills, 90210 (1990–2000).
  Fact 1.8: Aaron Spelling's works include the TV program 7th Heaven (1996–2007).
  Fact 1.9: Aaron Spelling's works include the TV program Charmed (1998–2006).
  Fact 1.10: Aaron Spelling also served as producer of Mod Squad (1968–1973).
  Fact 1.11: Aaron Spelling also served as producer of The Rookies (1972–1976).
  Fact 1.12: Aaron Spelling also served as producer of Sunset Beach (1997–1999).
Sentence 2: This was one of the few failures from Aaron Spelling's production company in its history, since it was picked by ABC to debut right after the Super Bowl in 1985 and was heavily promoted during the game. The promotion resulted in high ratings at first, but the series was cancelled three months into its run, after ranking 40th out of 104 programs that aired that season with an average 15.76 household rating, according to TVTango.com. The ratings decline was blamed on ABC's repeated changing of the show's timeslot before settling on Monday nights at 10:00 p.m., known as "the graveyard slot."
  Fact 2.0: The show was one of the few failures from Aaron Spelling's production company in its history.
  Fact 2.1: ABC picked the show to debut right after the Super Bowl in 1985.
  Fact 2.2: The show was heavily promoted during the Super Bowl game.
  Fact 2.3: The promotion resulted in high ratings for the show at first.
  Fact 2.4: The show was cancelled three months into its run.
  Fact 2.5: The show ranked 40th out of 104 programs that aired that season.
  Fact 2.6: The show had an average 15.76 household rating, according to TVTango.com.
  Fact 2.7: The ratings decline was blamed on ABC's repeated changing of the show's timeslot.
  Fact 2.8: ABC settled on Monday nights at 10:00 p.m. for the show.
  Fact 2.9: That Monday 10:00 p.m. slot was known as "the graveyard slot."

Retrieved items:
<item 1>
Don Draper
Don Draper Mad Men character Jon Hamm as Don Draper First appearance ``Smoke Gets in Your Eyes ''(1.01) Last appearance`` Person to Person'' (7.14) Created by
Matthew Weiner Portrayed by Jon Hamm Brandon Killham (Young Dick Whitman) Information Full name Donald Francis Draper Nickname (s) Don, Dick Aliases Richard
Whitman (birth name) Occupation Senior Partner and Creative Director, Sterling Cooper & Partners (season 6 -- present; End of Season 7 Part 1 for Creative
Director) Founding Partner, Sterling Cooper Draper Pryce (seasons 4 -- 6) Creative Director, Sterling Cooper (seasons 1 -- 3) Family Archibald Whitman
Evangeline Abigail Whitman (stepmother) Uncle Mac (stepfather) Spouse (s) Megan Calvet (1965 -- 1970) Betty Hofstadt (1953 -- 1964) Anna M. Draper (widow of
real Don Draper, div. 1953) Children Sally Beth Draper (daughter) Robert ``Bobby ''Draper (son) Eugene Scott Draper (son) Relatives Adam Whitman (half brother)
</item 1>

<item 2>
The World's Billionaires
Charles Charles Koch $48.3 billion 81 United States Koch Industries 7000800000000000000 ♠ 8 Koch, David David Koch $48.3 billion 76 United States Koch
Industries 7001100000000000000 ♠ 10 Bloomberg, Michael Michael Bloomberg $47.5 billion 75 United States Bloomberg L.P.
</item 2>

<item 3>
Richard Stallman
In 1985, Stallman published the GNU Manifesto, which outlined his motivation for creating a free operating system called GNU, which would be compatible with
Unix. The name GNU is a recursive acronym for "GNU's Not Unix". Soon after, he started a nonprofit corporation called the Free Software Foundation to employ
free software programmers and provide a legal infrastructure for the free software movement. Stallman is the nonsalaried president of the FSF, which is a
501(c)(3) nonprofit organization founded in Massachusetts. Stallman popularized the concept of copyleft, a legal mechanism to protect the modification and
redistribution rights for free software. It was first implemented in the GNU Emacs General Public License, and in 1989 the first program-independent GNU General
Public License (GPL) was released. By then, much of the GNU system had been completed.
</item 3>

<item 4>
John Crockett (frontiersman)
John Crockett (circa 1753 – after 1802) was an American frontiersman and soldier, and the father of David "Davy" Crockett.
</item 4>

<item 5>
Jim McIntyre (basketball)
Reverend James McIntyre (1927 – December 10, 2005) was an American basketball player for the University of Minnesota from 1945–46 to 1948–49. A native of
Minneapolis, Minnesota, he led Patrick Henry High School to two state championships before becoming a two-time consensus All-American at Minnesota. McIntyre is
recognized as being the University of Minnesota's first true "big man." Standing at and playing the center position, he was especially large for players of the
late 1940s era. During his career, he was a two-time First Team All-Big Ten Conference and one-time Second Team All-Big Ten selection. McIntyre scored
1,223 points and had set a then-single season Minnesota scoring record of 360 points.
</item 5>

<item 6>
List of Family Guy cast members
Alex Borstein voices Lois Griffin, Asian correspondent Tricia Takanawa, Loretta Brown and Lois' mother Barbara Pewterschmidt. Borstein was asked to provide a
voice for the pilot while she was working on MADtv. She had not met MacFarlane or seen any of his artwork and said it was ``really sight unseen ''. At the time,
Borstein performed in a stage show in Los Angeles, in which she played a redhead mother whose voice she had based on one of her cousins. The voice was
originally slower (and deeper for the original series), but when MacFarlane heard it, he replied`` Make it a little less fucking annoying... and speed it up, or
every episode will last four hours.''
</item 6>

<item 7>
MacGruder and Loud
This was one of the few failures from Aaron Spelling's production company in its history, since it was picked by ABC to debut right after the Super Bowl in 1985
and was heavily promoted during the game. The promotion resulted in high ratings at first, but the series was cancelled three months into its run, after ranking
40th out of 104 programs that aired that season with an average 15.76 household rating, according to TVTango.com. The ratings decline was blamed on ABC's
repeated changing of the show's timeslot before settling on Monday nights at 10:00 p.m., known as "the graveyard slot."
</item 7>

<item 8>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 8>

<item 9>
Mark Starowicz
Born in Worksop, England, the son of Polish émigrés, he and his family immigrated to Montreal in 1954. He attended Loyola High School and received a B.A. from
McGill University in 1968. In 1964, he started as a reporter for the "Montreal Gazette". He moved to the "McGill Daily" in 1968 and to the "Toronto Star" in
1969.
</item 9>

<item 10>
The World's Billionaires
In 2017, there was a record of 2,043 people on the list, which is the first time over 2,000 people were listed, that included 195 newcomers that included 76
from China and 25 from the U.S.; there were 56 people under 40 and it had a record of 227 women. The average net worth of the list came in at US $3.75 billion,
down US $110 million from 2015. Added together, the total net worth for 2017's billionaires was US $7.67 trillion, up from US $7.1 trillion in 2015. As of 2017,
Microsoft founder Bill Gates has topped the list 18 of the past 23 years.
</item 10>

<item 11>
Economic inequality
In many countries, there is a Gender pay gap in favor of males in the labor market. Several factors other than discrimination may contribute to this gap. On
average, women are more likely than men to consider factors other than pay when looking for work, and may be less willing to travel or relocate. Thomas Sowell,
in his book Knowledge and Decisions, claims that this difference is due to women not taking jobs due to marriage or pregnancy, but income studies show that that
does not explain the entire difference. A U.S. Census's report stated that in US once other factors are accounted for there is still a difference in earnings
between women and men. The income gap in other countries ranges from 53% in Botswana to -40% in Bahrain.
</item 11>

<item 12>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 12>

<item 13>
Liliana Mumy
Her father is actor Bill Mumy. Among his many roles, her father appeared as a child in the 1961 The Twilight Zone episode ``It's a Good Life '', and Liliana
appeared with her father, as his child, in the revival series' 2003 sequel episode`` It's Still a Good Life''. She currently voices Beth Tezuka, in the animated
web series Bravest Warriors and Leni Loud in the Nickelodeon TV series The Loud House, and has been joined by her father on some episodes of both shows.
</item 13>

<item 14>
100% English
100% English is a Channel 4 television programme shown in November 2006 in the United Kingdom. It looked at the genetic makeup of English people who considered
themselves to be ethnically English and found that while all had an ethnic makeup similar to people of European descent, a minority discovered genetic markers
from North Africa and the Middle East from several generations before they were born. The presenter was Andrew Graham-Dixon. The test results were interpreted
by DNAPrint Genomics, based in Sarasota, Florida, United States.
</item 14>

<item 15>
Living Loud
Living Loud was a recording project featuring bass player and songwriter Bob Daisley, Uriah Heep drummer Lee Kerslake, guitarist Steve Morse of Deep Purple and
Cold Chisel singer Jimmy Barnes. Deep Purple keyboards player Don Airey made a guest appearance.
</item 15>

<item 16>
Ranald MacDonald of Smerby
Ranald MacDonald of Smerby, also known as Ranald MacJames () was a son of James MacDonald, 6th of Dunnyveg and Agnes Campbell, daughter of Colin Campbell, 3rd
Earl of Argyll. He was granted Smerby Castle from his father. He was a hostage for the good behaviour of his family together with his nephew James held by Sir
Lachlan Mor Maclean. He was in charge of the garrison of troops within Loch Gorm Castle and surrendered the castle to Sir John Campbell of Cawdor on 28 January
1615. Ranald died in 1616, and was buried at Saddell Abbey.
</item 16>

<item 17>
Household income in the United States
Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the
mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all
households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends
to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US
Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
</item 17>

<item 18>
Myron Orfield
Myron Orfield (born July 27, 1961) is an American law professor at the University of Minnesota, director of its Institute on Metropolitan Opportunity, and a
former non-resident senior fellow at the Brookings Institution. He has been called "the most influential social demographer in America's burgeoning regional
movement." Orfield teaches and writes in the fields of civil rights, state and local government, state and local finance, land use, questions of regional
governance, and the legislative process. He is known for developing a classification scheme for U.S. suburbs (based on stage of development, social stress and
fiscal capacity), documenting suburban racial change and resegregation, and for developing innovative regional land use, public finance, and governmental
reforms. He is a former member of the Minnesota Legislature, having served in both the state house (1991-2001) and senate (2001-2003) and is the younger brother
of Gary Orfield, a political scientist at UCLA.
</item 18>

<item 19>
Dana MacDuff
He and his older brother, Brandon R. MacDuff (born 1954), a 1972 graduate of Blair High School, have formed Oakdale Pictures, a production company in Reno.
</item 19>

<item 20>
Ľudovít Štúr
Ľudovít Velislav Štúr (; ; 28 October 1815, Uhrovec (Zayugróc), near Bánovce nad Bebravou (Bán) – 12 January 1856, Modra (Modor)), known in his era as Ludevít
Štúr, was the leader of the Slovak national revival in the 19th century, and the author of the Slovak language standard, eventually leading to the contemporary
Slovak literary language. Štúr was an organizer of the Slovak volunteer campaigns during the Hungarian Revolution of 1848. He was also a politician, poet,
journalist, publisher, teacher, philosopher, linguist and member of the Hungarian Parliament.
</item 20>

<item 21>
Big Mouth (TV series)
Nick Kroll as: Nick Birch, an adolescent boy, with a mother named Diane who babies him and father named Elliot who overshares. He also has an older brother
named Judd and a sister named Leah. Maurice the Hormone Monster, a wild thing - type monster who follows Andrew around and is responsible for his brooding
sexual desires, which frequently occur at inappropriate moments. Coach Steve, the middle school gym class teacher, who is incompetent and overly talkative,
often trying to get his colleagues -- or even the students -- to hang out (often to no avail). It is heavily implied that the coach may be mentally disabled.
Kroll also voices Lola, Lady Liberty, a ladybug, Joe Walsh, the ghosts of Picasso and Richard Burton, and Sylvester Stallone.
</item 21>

<item 22>
William Bross Lloyd
William Bross Lloyd (February 24, 1875 – June 30, 1946) was an American attorney and political activist. The oldest son of the muckraking journalist Henry
Demarest Lloyd and Jessie Bross, daughter of "Chicago Tribune" founder William Bross, William Bross Lloyd is best remembered as a founding member and financial
angel of the fledgling Communist Labor Party of America, forerunner of the Communist Party USA.
</item 22>

<item 23>
Randy Conrads
Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc.
Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001
Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
</item 23>

<item 24>
Mark Schultz (comics)
Mark Schultz (; born June 7, 1955) is an American writer and illustrator of books and comics. His most widely recognized work is his self-created and owned
comic book series, "Xenozoic Tales," about a post-apocalyptic world where dinosaurs and other prehistoric creatures coexist with humans. He is also the current
writer of the "Prince Valiant" comic strip.
</item 24>

<item 25>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is well known for playing the role of Adam
Kendall on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 25>

<item 26>
Household income in the United States
One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the
Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
</item 26>

<item 27>
John Henry, an American Legend
John Henry, an American Legend is a 1965 children's picture book by American author and illustrator Ezra Jack Keats In this book, it shows that John Henry, a
hard working miner tries to beat the steam drill. He used a 20-pound hammer against a steam drill. Whoever won would get 100 dollars and new clothes. In the end
John Henry won the competition, but he also broke inside. He puts his hammer on top of his chest and dies in honor. "A man ain't nothin' but a man".
</item 27>

<item 28>
Big Chuck and Lil' John
Charles "Big Chuck" Schodowski (born June 28, 1934) and "Lil' John" Rinaldi (born January 20, 1946) – together commonly known as Big Chuck and Lil' John – are a
duo of entertainers who served as late-night horror hosts of The Big Chuck and Lil' John Show on television station WJW in Cleveland, Ohio from 1979 to 2007. In
addition to hosting a movie with a live audience, they also performed original sketch comedy routines. At the end of each sketch was a very distinctive laugh
(see external links section below) voiced by comedian/actor Jay Lawrence, who was a disc jockey for KYW radio in Cleveland during the early 1960s.
</item 28>

<item 29>
Donald Alexander MacKinnon
Donald Alexander MacKinnon (22 February 1863 – 20 April 1928) was a Canadian teacher, lawyer, politician, author, and the eighth Lieutenant Governor of Prince
Edward Island from 1904 to 1910.
</item 29>

<item 30>
Larry Norman
Larry David Norman (April 8, 1947 – February 24, 2008) was an American musician, singer, songwriter, record label owner, and record producer. He is considered
to be one of the pioneers of Christian rock music, and released more than 100 albums.
</item 30>

<item 31>
William Alfred
William Alfred (August 16, 1922 – May 20, 1999) was a playwright and Professor of English literature at Harvard University. He was born in Brooklyn, New York,
and served in the Army tank corps and quartermaster's corps in World War II. He received a B.A. from Brooklyn College in 1948, and received an M.A. in English
from Harvard in 1949. He earned his Ph.D. at Harvard in 1954. He began teaching at Harvard that same year and was appointed full professor in 1963, and in 1980
named Abbott Lawrence Lowell Professor of the Humanities. He retired in 1991.
</item 31>

<item 32>
Chrétien DuBois
Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr.,
painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film
director George Lucas. W. E. B. Du Bois is also said to be a descendant.
</item 32>

<item 33>
Russell T. McCutcheon
Russell Tracey McCutcheon (born 1961) is a Canadian religion scholar with a PhD in religious studies from the University of Toronto in 1995. He is a professor
and was department chair from 2001 to 2009 at the University of Alabama. He was one of the editors of the quarterly periodical "Method & Theory in the Study of
Religion", 1997–2001. In 2005, McCutcheon was elected President of the Council of Societies for the Study of Religion, headquartered at Rice University. He is
the founder and series editor for the anthology series, Critical Categories in the Study of Religion.
</item 33>

<item 34>
History of taxation in the United States
Congress enacted an income tax in October 1913 as part of the Revenue Act of 1913, levying a 1% tax on net personal incomes above $3,000, with a 6% surtax on
incomes above $500,000. By 1918, the top rate of the income tax was increased to 77% (on income over $1,000,000, equivalent of 15,300,000 in 2012 dollars) to
finance World War I. The average rate for the rich however, was only 15%. The top marginal tax rate was reduced to 58% in 1922, to 25% in 1925 and finally to
24% in 1929. In 1932 the top marginal tax rate was increased to 63% during the Great Depression and steadily increased, reaching 94% (on all income over
$200,000, equivalent of 2,500,000 in 2012 dollars) in 1945. During World War II, Congress introduced payroll withholding and quarterly tax payments.
</item 34>

<item 35>
Bruce Davidson (photographer)
Bruce Landon Davidson (born September 5, 1933) is an American photographer. He has been a member of the Magnum Photos agency since 1958. His photographs,
notably those taken in Harlem, New York City, have been widely exhibited and published. He is known for photographing communities usually hostile to outsiders.
</item 35>

<item 36>
Mr. Lawrence
Douglas Lawrence Osowski, credited as Mr. Lawrence and sometimes Doug Lawrence, is an American voice actor, writer, director, comedian, and storyboard artist.
He is known for his work as a writer and actor for the animated series Rocko's Modern Life and SpongeBob SquarePants.
</item 36>

<item 37>
IPod
On June 11, 2006, the British tabloid The Mail on Sunday reported that iPods are mainly manufactured by workers who earn no more than US$50 per month and work
15-hour shifts. Apple investigated the case with independent auditors and found that, while some of the plant's labour practices met Apple's Code of Conduct,
others did not: employees worked over 60 hours a week for 35% of the time, and worked more than six consecutive days for 25% of the time.
</item 37>

<item 38>
Charles Mingus
Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los
Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United
States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German
American, African American, and Native American.
</item 38>

<item 39>
Deep Roy
Deep Roy (born Mohinder Purba; 1 December 1957), sometimes credited as Roy Deep, is a Anglo - Indian actor, stuntman, puppeteer and comedian. Due to his
diminutive size (stated by IMDB to be 4'4 ''or 132 cm), he has appeared in a number of similar - sized roles, such as the Oompa - Loompas in Charlie and the
Chocolate Factory, Keenser in Star Trek and subsequent films (``Kelvin Timeline''), and in television series such as The X-Files, Doctor Who and Eastbound &
Down.
</item 39>

<item 40>
Griffin Greene
Griffin Greene (1749–1804) served as a commissary, paymaster, and quartermaster to the Continental Army during the American Revolutionary War. He was
subsequently a pioneer to the Ohio Country, helping establish Marietta, Ohio as the first permanent American settlement of the new United States in the
Northwest Territory.
</item 40>

<item 41>
Derek Drymon
Derek Drymon (born November 19, 1968) is an American writer, storyboard artist, television director, executive producer, and supervising producer. He has worked
on numerous animated cartoon productions of the 1990s and 2000s, best known for his work on "Rocko's Modern Life", "SpongeBob SquarePants" and "Adventure Time".
</item 41>

<item 42>
Zach McGowan
Zachary Brendan McGowan (born May 5, 1980) is an American film and television actor and voice - over artist. He is known for his roles in television series
Shameless as Jody, Agents of S.H.I.E.L.D. as Anton Ivanov / The Superior, Black Sails as Charles Vane, and The 100 as Roan. Other highlights include parts in
the films Terminator Salvation, The Hunt for Eagle One, and the sequel The Hunt for Eagle One: Crash Point. He guest - starred in the television series Numbers,
CSI: Miami, and Cold Case, with voice - over work for the Scream Awards, Animal Planet and the video games Tom Clancy's Ghost Recon: Future Soldier, Resident
Evil: Operation Raccoon City, and Iron Man.
</item 42>

<item 43>
Larry Richardson
Larry Richardson (August 9, 1927- June 17, 2007) was an American bluegrass and old time banjoist and guitarist from Galax, Virginia. He is known for his work
with the Lonesome Pine Fiddlers, Bill Monroe and His Bluegrass Boys, and the Blue Ridge Boys.
</item 43>

<item 44>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is known for playing the role of Adam Kendall
on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 44>

<item 45>
United States House of Representatives
As of December 2014, the annual salary of each Representative is $174,000. The Speaker of the House and the Majority and Minority Leaders earn more: $223,500
for the Speaker and $193,400 for their party leaders (the same as Senate leaders). A cost - of - living - adjustment (COLA) increase takes effect annually
unless Congress votes to not accept it. Congress sets members' salaries; however, the Twenty - seventh Amendment to the United States Constitution prohibits a
change in salary (but not COLA) from taking effect until after the next election of the whole House. Representatives are eligible for retirement benefits after
serving for five years. Outside pay is limited to 15% of congressional pay, and certain types of income involving a fiduciary responsibility or personal
endorsement are prohibited.
</item 45>

<item 46>
Yoko Matsuoka McClain
Yoko Matsuoka McClain (January 1, 1924 – November 2, 2011) was a Japanese-born American professor of Japanese language and literature at the University of
Oregon. She was the granddaughter of Japanese novelist, Natsume Sōseki, from her maternal lineage.
</item 46>

<item 47>
Ben Shuldiner
Shuldiner (b. April 19, 1977) was raised in New York, though his family moved considerably when he was a child due to his father Joseph Shuldiner's involvement
in the movement to improve public housing (Joseph Shuldiner eventually became an undersecretary of housing in the Clinton Administration). When Ben Shuldiner
attended Harvard University as an undergraduate, he became involved in labor activism and was selected to join the inaugural class of the AFL-CIO’s Union
Summer, where he worked organizing day care workers in urban Chicago. On campus, he co-founded Harvard’s Progressive Student Labor Movement to fight for living
wages for university employees and also served as a sports writer for The Harvard Crimson. In addition to his primary study of History of Science, he took
graduate-level education courses to earn his teaching credentials and graduated Magna Cum Laude in 1999.
</item 47>

<item 48>
Daniel Dunklin
Daniel Dunklin (January 14, 1790 – August 25, 1844) was the fifth Governor of Missouri, serving from 1832 to 1836. He also served as the state's third
Lieutenant Governor. Dunklin is considered the "Father of Public Schools" in Missouri. Dunklin was also the father-in-law of Missouri Lieutenant Governor
Franklin Cannon. Dunklin County, in the Missouri bootheel, is named so in his honor.
</item 48>

<item 49>
Jamieson Price
Jamieson Kent Price (born April 28, 1961) is an American voice actor, best known for his deep and booming voice for numerous anime and video games. He is known
as the voice of Largo the Black Lion in "Tales of the Abyss", Iron Tager from the "BlazBlue" series, the Count of Monte Cristo in "Gankutsuou", Ovan in
".hack//G.U.", and Galbalan, the main villain of "" and Milton Grimm from "Ever After High". Price also had a part in the 2000 movie "The Patriot".
</item 49>

<item 50>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 50>

<item 51>
Jack McFarland
In season three, Jack undertakes a search for his biological father, which ends when he discovers that his father died several years back. Jack does, however,
meet Elliot (Michael Angarano), his own biological son, whom he fathered by depositing at a sperm bank as a teenager so that he could buy a leather jacket. He
later discovers that the boy's mother Bonnie (Rosie O'Donnell) is a lesbian; she was a nurse at the sperm bank who stole Jack's deposit and was inseminated with
it.
</item 51>

<item 52>
Economy of the United States
The nation's economy is fueled by abundant natural resources, a well - developed infrastructure, and high productivity. It has the second - highest total -
estimated value of natural resources, valued at $45 trillion in 2016. Americans have the highest average household and employee income among OECD nations, and
in 2010, they had the fourth - highest median household income, down from second - highest in 2007. The United States has held the world's largest national
economy (not including colonial empires) since at least the 1890s. It is the world's third - largest producer of oil and natural gas. In 2016, it was the
world's largest trading nation as well as its second - largest manufacturer, representing a fifth of the global manufacturing output. The U.S. also has both the
largest economy and the largest industrial sector, at 2005 prices according to the UNCTAD. The U.S. not only has the largest internal market for goods, but also
dominates the trade in services. U.S. total trade amounted to $4.92 trillion in 2016. Of the world's 500 largest companies, 134 are headquartered in the US.
</item 52>

<item 53>
Dagmar Dolby
Dagmar Dolby is the widow of the surround sound pioneer Ray Dolby, who died in 2013. According to "Forbes", she has a net worth of $4.1 billion in January 2018.
</item 53>

<item 54>
List of Family Guy cast members
Mila Kunis voices Meg Griffin. Kunis won the role after auditions and a slight rewrite of the character, in part due to her performance on That '70s Show.
MacFarlane called Kunis back after her first audition, instructing her to speak slower, and then told her to come back another time and enunciate more. Once she
claimed that she had it under control, MacFarlane hired her. Kunis described her character as ``the scapegoat ''. She further explained,`` Meg gets picked on a
lot. But it's funny. It's like the middle child. She is constantly in the state of being an awkward 14 - year - old, when you're kind of going through puberty
and what - not. She's just in a perpetual mode of humiliation. And it's fun.''
</item 54>

<item 55>
Gerd Ludwig
Gerd Ludwig (birth name Gerhard Erich Ludwig, born March 17, 1947 in Alsfeld, Hesse, Germany) is a German-American documentary photographer and photojournalist.
</item 55>

<item 56>
Graeme Goodall
Graeme Goodall (1932 – 3 December 2014) was an Australian recording engineer and record label owner who was a key figure in the early days of Jamaica's
recording industry, constructing several of the Island's studios, co-founding Island Records, and operating other labels in the United Kingdom releasing
Jamaican music.
</item 56>

<item 57>
Jean-Michel Oughourlian
Jean-Michel Oughourlian was born on 20 August 1940 in Beirut, Lebanon, to an Armenian father who fled the 1915-1922 genocide and a Colombian mother. He arrived
in France at the age of ten.
</item 57>

<item 58>
Roy MacSkimming
Born in Ottawa, Ontario and educated at the University of Toronto, MacSkimming broke into book publishing in 1964 at Clarke, Irwin and later co-founded New
Press, one of Canada's leading small presses of the 1970s. He has been books editor and literary columnist at "The Toronto Star", and has contributed to a
number of newspapers and periodicals, including "The Globe and Mail", "The Ottawa Citizen", "Maclean's" and "Saturday Night". MacSkimming has served as
publishing officer with the Canada Council for the Arts, and policy director of the Association of Canadian Publishers.
</item 58>

<item 59>
Lewis A. Grant
Lewis Addison Grant (January 17, 1828 – March 20, 1918) was a teacher, lawyer, soldier in the Union Army during the American Civil War, and later United States
Assistant Secretary of War. He was among the leading officers from the state of Vermont, and received the Medal of Honor for "personal gallantry and
intrepidity."
</item 59>

<item 60>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 60>

<item 61>
Morgan Crofton
Morgan Crofton (1826, Dublin, Ireland – 1915, Brighton, England) was an Irish mathematician who contributed to the field of geometric probability theory. He
also worked with James Joseph Sylvester and contributed an article on probability to the 9th edition of the Encyclopædia Britannica. Crofton's formula is named
in his honour.
</item 61>

<item 62>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 62>

<item 63>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 63>

<item 64>
Henry Ford
Although Ford did not invent the automobile or the assembly line, he developed and manufactured the first automobile that many middle-class Americans could
afford. In doing so, Ford converted the automobile from an expensive curiosity into a practical conveyance that would profoundly impact the landscape of the
20th century. His introduction of the Model T automobile revolutionized transportation and American industry. As the owner of the Ford Motor Company, he became
one of the richest and best-known people in the world. He is credited with "Fordism": mass production of inexpensive goods coupled with high wages for workers.
Ford had a global vision, with consumerism as the key to peace. His intense commitment to systematically lowering costs resulted in many technical and business
innovations, including a franchise system that put dealerships throughout most of North America and in major cities on six continents. Ford left most of his
vast wealth to the Ford Foundation and arranged for his family to control the company permanently.
</item 64>

<item 65>
Richmond, Virginia
As of the census of 2000, there were 197,790 people, 84,549 households, and 43,627 families residing in the city. The population density was 3,292.6 people per
square mile (1,271.3/km²). There were 92,282 housing units at an average density of 1,536.2 per square mile (593.1/km²). The racial makeup of the city was 38.3%
White, 57.2% African American, 0.2% Native American, 1.3% Asian, 0.1% Pacific Islander, 1.5% from other races, and 1.5% from two or more races. Hispanic or
Latino of any race were 2.6% of the population.
</item 65>

<item 66>
Deep Roy
Deep Roy (born Mohinder Purba; 1 December 1957), sometimes credited as Roy Deep, is a Kenyan - English actor, stuntman, puppeteer and comedian. Due to his
diminutive size (stated by IMDB to be 4'4 ''or 132 cm), he has appeared in a number of similar - sized roles, such as the Oompa - Loompas in Charlie and the
Chocolate Factory, Keenser in Star Trek and subsequent films (``Kelvin Timeline''), and in television series such as The X-Files, Doctor Who and Eastbound &
Down.
</item 66>

<item 67>
Liberia
Numerous immigrants have come as merchants and become a major part of the business community, including Lebanese, Indians, and other West African nationals.
There is a high percentage of interracial marriage between ethnic Liberians and the Lebanese, resulting in a significant mixed-race population especially in and
around Monrovia. A small minority of Liberians of European descent reside in the country.[better source needed] The Liberian constitution restricts citizenship
to people of Black African descent.
</item 67>

<item 68>
Stephen Russell
Stephen Russell is an American actor, writer, theater director, and voice actor best known for his voice acting in the "Thief" video game series as the
protagonist Garrett and the Mister Handys in the "Fallout" series.
</item 68>

<item 69>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 69>

<item 70>
USS MacLeish (DD-220)
USS "MacLeish" (DD-220/AG-87) was a "Clemson"-class destroyer in the United States Navy during World War II. She was named for Lieutenant Kenneth MacLeish.
</item 70>

<item 71>
Vern McGrew
McGrew undertook post-graduate study at the University of Texas and later the University of Texas Law School. He signed up for military service from 1954 to
1956. He did not take part in athletics in his later life and instead used his studies to gain a placement at Humble Oil, at which he spent 30 years of his
working life. He retired in the 1980s and lived until the age of 82. He died at Methodist Hospital in Houston.
</item 71>

<item 72>
Szlachta
In Lithuania Propria and in Samogitia prior to the creation of the Kingdom of Lithuania by Mindaugas, nobles were named die beste leuten in sources that were
written in German language. In the Lithuanian language nobles were named ponai. The higher nobility were named 'kunigai' or 'kunigaikščiai' (dukes)—i.e.,
loanword from Scandinavic konung. They were the established local leaders and warlords. During the development of the state they gradually became subordinated
to higher dukes, and later to the King of Lithuania. Because of expansion of Lithuanian duchy into lands of Ruthenia in the mid of 14th century a new term
appeared to denominate nobility bajorai—from Ruthenian (modern Ukrainian and Belarusian languages) бояре. This word to this day is used in Lithuanian language
to name nobility, not only for own, but also for nobility of other countries.
</item 72>

<item 73>
The World's Billionaires
In 2018, there was a record of 2,208 people on the list, that included 259 newcomers mostly from China and the U.S.; there were 63 people under 40 and it had a
record number of 256 women. The average net worth of the list came in at US $4.1 billion, up US $350 million from 2017. Added together, the total net worth for
2018's billionaires was US $9.1 trillion, up from US $7.67 trillion in 2017. As of 2018, Microsoft founder Bill Gates has topped the list 18 of the past 24
years, while Amazon founder Jeff Bezos is ranked at the top for the first time and he became the first to reach the $100 billion mark.
</item 73>

<item 74>
Mike Dow
Mike Dow was born in South Carolina and was raised as a foster child. He had a troubled childhood. His father left his family when he was ten and his mother
suffered from mental illness. As a consequence Mike became a ward of the state. Later at about the age of fourteen, he was taken in by his maternal grandfather,
Henry Gainous.
</item 74>

<item 75>
Dwight B. Heath
Dwight B. Heath (born November 19, 1930) is Research Professor of Anthropology at Brown University in Providence, Rhode Island. He has published extensively in
many areas of anthropology, especially on the subject of alcohol drinking patterns and their relationship to culture. Heath earned his Ph.D. from Yale in 1959,
as well as his undergraduate degree from Harvard. Heath has critiqued the viability of neo-prohibitionism as an effective approach to reducing alcohol abuse and
consults on a diversity of issues with governments and scientific organizations around the world.
</item 75>

<item 76>
Robert M. Young (director)
Robert Milton Young, usually known as Robert M. Young (born November 22, 1924 in New York City, New York), is an American multi-award-winning screenwriter,
director, cinematographer and producer. In 1985 he was a member of the jury at the 14th Moscow International Film Festival. He has frequently cast Edward James
Olmos in his movies, directing him in "Alambrista!" (1977), "The Ballad of Gregorio Cortez" (1982), "Saving Grace" (1986), "Triumph of the Spirit" (1989),
"Talent for the Game" (1991), "Roosters" (1993), "Slave of Dreams" (1995) and "Caught" (1996). He produced Olmos's directorial debut, "American Me" (1992).
</item 76>

<item 77>
Philadelphia
According to the Census Bureau, the median household income in 2013 was $36,836, down 7.9 percent from 2008 when the median household income was $40,008 (in
2013 dollars). For comparison, the median household income among metropolitan areas was $60,482, down 8.2 percent in the same period, and the national median
household income was $55,250, down 7.0 percent from 2008. The city's wealth disparity is evident when neighborhoods are compared. Residents in Society Hill had
a median household income of $93,720 while residents in one of North Philadelphia's districts reported the lowest median household income, $14,185.
</item 77>

<item 78>
Kanye West
On January 5, 2012, West announced his establishment of the creative content company DONDA, named after his late mother Donda West. In his announcement, West
proclaimed that the company would "pick up where Steve Jobs left off"; DONDA would operate as "a design company which will galvanize amazing thinkers in a
creative space to bounce their dreams and ideas" with the "goal to make products and experiences that people want and can afford." West is notoriously secretive
about the company's operations, maintaining neither an official website nor a social media presence. In stating DONDA's creative philosophy, West articulated
the need to "put creatives in a room together with like minds" in order to "simplify and aesthetically improve everything we see, taste, touch, and feel.".
Contemporary critics have noted the consistent minimalistic aesthetic exhibited throughout DONDA creative projects.
</item 78>

<item 79>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 79>

<item 80>
Gerry McAvoy
John Gerrard McAvoy (born 19 December 1951) is a Northern Irish blues rock bass guitarist. He played with blues rock musician Rory Gallagher between 1970 and
1991, and then with Nine Below Zero until 2011.
</item 80>

<item 81>
Dana MacDuff
He was born in Pasadena, California, to the actor Tyler MacDuff and the former Beverlie May Anderson (born 1930), who divorced in 1961. He is named for his
father's close friend, the actor Dana Andrews. He graduated in 1974 from Blair International Baccalaureate School in Pasadena. Like his father, Dana MacDuff
served in the United States Navy, having been on active duty from 1974–1977. He then worked as a page at the American Broadcasting Company. After working in
features for a time, he accepted a position as a floor and stage manager with the BBC in Belfast, Northern Ireland. He returned to Hollywood in 1995 to produce
films.
</item 81>

<item 82>
Elon Musk
Elon Reeve Musk FRS (/ ˈiːlɒn /; born June 28, 1971) is a business magnate, investor and engineer. He is the founder, CEO, and lead designer of SpaceX;
co-founder, CEO, and product architect of Tesla, Inc.; co-founder and CEO of Neuralink; and co-founder of PayPal. In December 2016, he was ranked 21st on the
Forbes list of The World's Most Powerful People. As of August 2018, he has a net worth of $20.2 billion and is listed by Forbes as the 46th - richest person in
the world.
</item 82>

<item 83>
Millionaire
At the end of 2017, there were estimated to be just over 15 million US $millionaires or high - net - worth individual (HNWIs) in the world. The United States
had the highest number of HNWIs (5,047,000) of any country, while New York City had the most HNWIs (393,500) among cities.
</item 83>

<item 84>
Alex MacFarlane
Alex MacFarlane is an intersex person born with XXY sex chromosomes in Victoria, Australia. Alex MacFarlane is believed to be the first holder of an
indeterminate birth certificate and passport.
</item 84>

<item 85>
List of Back to the Future characters
George Douglas McFly (portrayed by Crispin Glover in Back to the Future and by Jeffrey Weissman in Back to the Future Part II and Back to the Future Part III
and voiced by Michael X. Sommers in Back to the Future: The Game) is the father of Marty, Linda and Dave from the union with his wife Lorraine Baines McFly.
Although he is one of the main characters in the first movie, George only makes cameos in Back to the Future Part II and Back to the Future Part III.
</item 85>

<item 86>
Construction
In 2010 a salary survey revealed the differences in remuneration between different roles, sectors and locations in the construction and built environment
industry. The results showed that areas of particularly strong growth in the construction industry, such as the Middle East, yield higher average salaries than
in the UK for example. The average earning for a professional in the construction industry in the Middle East, across all sectors, job types and levels of
experience, is £42,090, compared to £26,719 in the UK. This trend is not necessarily due to the fact that more affluent roles are available, however, as
architects with 14 or more years experience working in the Middle East earn on average £43,389 per annum, compared to £40,000 in the UK. Some construction
workers in the US/Canada have made more than $100,000 annually, depending on their trade.
</item 86>

<item 87>
Bryton James
Bryton Eric McClure (born August 17, 1986), also credited as Bryton James and Bryton, is an American actor, voice artist and singer. As a child actor, he played
Richie Crawford on the ABC / CBS sitcom, Family Matters. He currently plays Devon Hamilton on the CBS soap opera The Young and the Restless.
</item 87>

<item 88>
Clancy Brown
Clarence J. ``Clancy ''Brown III (born January 5, 1959) is an American actor and voice actor known for his roles as the Kurgan in the fantasy film Highlander
(1986), Captain Byron Hadley in the prison drama film The Shawshank Redemption (1994) and Brother Justin Crowe in the television series Carnivàle (2003 --
2005). Brown has also provided his voice to many films, television series, and video games, including Lex Luthor in various media, Doctor Neo Cortex in the
Crash Bandicoot video game series, and Mr. Krabs in the animated series SpongeBob SquarePants.
</item 88>

<item 89>
Tilman Fertitta
Tilman Joseph Fertitta (born June 25, 1957) is an American businessman and television personality. He is the chairman, CEO, and sole owner of Landry's, Inc.,
one of the largest restaurant corporations in the United States. In 2013, his net worth was estimated at $2.4 billion, placing him at No. 235 on the Forbes 400
list of the wealthiest Americans; Forbes calls him the ``World's Richest Restaurateur ''.
</item 89>

<item 90>
Income in the United Kingdom
According to the OECD the average household net - adjusted disposable income per capita is $27,029 a year (in USD, ranked 14 / 36 OECD countries), the average
household net financial wealth per capita is estimated at $60,778 (in USD, ranked 8 / 36), and the average net - adjusted disposable income of the top 20% of
the population is an estimated $57,010 a year, whereas the bottom 20% live on an estimated $10,195 a year giving a ratio of 5.6 (in USD, ranked 25 / 36).
</item 90>

<item 91>
Jean Grossholtz
Thelma Jean Grossholtz (born April 17, 1929) "Professor Emeritus of Politics and Women's Studies" at Mount Holyoke College in South Hadley, Massachusetts. Jean
is a feminist-activist whose dedication and expertise on social justice issues—poverty, water, food, and the effects of globalization, to name a few—have made
her a legend on the Mount Holyoke campus, in the Pioneer Valley of Massachusetts where she resides, and beyond.
</item 91>

<item 92>
Darker than Amber
Darker than Amber (1966) is the seventh novel in the Travis McGee series by John D. MacDonald. The plot begins when McGee and his close friend Meyer are fishing
underneath a bridge and a young woman, bound and weighted, is thrown over the bridge. It was adapted into a 1970 film of the same name.
</item 92>

<item 93>
The World's Billionaires
No. Name Net worth (USD) Age Nationality Source (s) of wealth 7000100000000000000 ♠ 1 Gates, Bill Bill Gates $86.0 billion 61 United States Microsoft
7000200000000000000 ♠ 2 Buffett, Warren Warren Buffett $75.6 billion 86 United States Berkshire Hathaway 7000300000000000000 ♠ 3 Bezos, Jeff Jeff Bezos $72.8
billion 53 United States Amazon.com 7000400000000000000 ♠ 4 Ortega, Amancio Amancio Ortega $71.3 billion 80 Spain Inditex, Zara 7000500000000000000 ♠ 5
Zuckerberg, Mark Mark Zuckerberg $56.0 billion 32 United States Facebook 7000600000000000000 ♠ 6 Slim, Carlos Carlos Slim $54.5 billion 77 Mexico América Móvil,
Grupo Carso 7000700000000000000 ♠ 7 Ellison, Larry Larry Ellison $52.2 billion 72 United States Oracle Corporation 7000800000000000000 ♠ 8 Koch,
</item 93>

<item 94>
The Loud House
Lynn Loud, Sr. (voiced by Brian Stepanek) -- He is the father of the Loud children. His whole face is unseen until ``11 Louds a Leapin '. ''Lynn Sr. often
breaks up fights between his children before it goes too far. In addition, Lynn Sr. does all the cooking in the family as he dreams of being a chef and open his
own restaurant someday. In`` Along Came a Sister'', it is revealed that he has a fear of spiders like Leni. In ``Anti-Social, ''it is revealed that he has a
band called the Clang with Kotaro.
</item 94>

<item 95>
Milwaukee
The median income for a household in the city is $32,216, and the median income for a family is $37,879. Males have a median income of $32,244 versus $26,013
for females. The per capita income for the city is $16,181. 21.3% of the population and 17.4% of families are below the poverty line. In 2010, rent increased an
averaged 3% for home renters in Milwaukee. Out of the total population, 31.6% of those under the age of 18 and 11.0% of those 65 and older are living below the
poverty line.
</item 95>

<item 96>
Louis F. Burns
Louis Francis Burns (January 2, 1920 – May 20, 2012) (Osage) was an American historian, author, and teacher, a leading expert on the history, mythology and
culture of the Osage Nation. Burns wrote more than a dozen books and scholarly works on the Osage people. In 2002 he was inducted into the Oklahoma Historians
Hall of Fame.
</item 96>

<item 97>
Black Cobain
Black Cobain attended Virginia State University, graduated magna cum laude, and obtained employment at the Boys & Girls Club, uncertain he could make a viable
living and income from his ambitions as an emcee. During this time, he linked with long-time friend and mentor, Le'Greg O. Harrison, and under his direction
began to professionalize his sound and actively exploit his talent through local performances, collaborations, sets, and freestyles. In 2009, Black signed to
The Board Administration as their first official signee and shortly thereafter left full-time employment to fully pursue emceeing as a career.
</item 97>

<item 98>
Ernest G. McClain
Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for
his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical
texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian
Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries.
McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic,
music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and
Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides
much of the missing mathematical detail for what scholars often call the Music of the Spheres.
</item 98>

<item 99>
Tim Long
Tim Long (born June 14, 1969) is a comedy writer born in Brandon, Manitoba, Canada. Tim calls Exeter, Ontario, Canada his home town and has written for "The
Simpsons", "Politically Incorrect", "Spy Magazine" and the "Late Show with David Letterman". Currently credited as a consulting producer on "The Simpsons", Long
was - until Season 20 - credited as an executive producer. His work has also recently appeared in the New York Times and The New Yorker. He also wrote the
episode "Mr Roboto" for YTV's "Mr. Young".
</item 99>

<item 100>
Michael T. Scott
Michael T. Scott is an American comedy writer, animation director and creator of the Happy Fatties online cartoon series, which has been featured on several
notable web video sites including, YouTube, Dailymotion, Yahoo! Video, Openfilm, Animation World Network, Crackle, Aniboom, Funny or Die and Newgrounds.
</item 100>
=== END ITEM id=da1bd3304a15d8ac ===

=== ITEM id=f7e0dd1fa41f08fa ===
Gold sentences and facts:
Sentence 0: Ethella Chupryk (Hungarian: Etelka Csuprik, Ukrainian: Етелла Чуприк, "Etella Chupryk", born 1964) is a Ukrainian pianist and Assistant Professor of piano at the Mykola Lysenko National Music Academy in Lviv, Ukraine.
  Fact 0.0: Ethella Chupryk's Hungarian name is Etelka Csuprik.
  Fact 0.1: Ethella Chupryk's Ukrainian name is Етелла Чуприк.
  Fact 0.2: Ethella Chupryk is also spelled Etella Chupryk.
  Fact 0.3: Ethella Chupryk was born in 1964.
  Fact 0.4: Ethella Chupryk is a Ukrainian pianist.
  Fact 0.5: Ethella Chupryk is an Assistant Professor of piano.
  Fact 0.6: Ethella Chupryk is an Assistant Professor of piano at the Mykola Lysenko National Music Academy.
  Fact 0.7: The Mykola Lysenko National Music Academy is in Lviv, Ukraine.
Sentence 1: In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras Shevchenko.
  Fact 1.0: In late February, large public rallies took place in Kiev.
  Fact 1.1: The rallies protested the election laws.
  Fact 1.2: The rallies took place on the eve of the March 26 elections to the USSR Congress of People's Deputies.
  Fact 1.3: The rallies called for the resignation of Volodymyr Scherbytsky.
  Fact 1.4: Volodymyr Scherbytsky was the first secretary of the Communist Party of Ukraine.
  Fact 1.5: Volodymyr Scherbytsky was lampooned as "the mastodon of stagnation."
  Fact 1.6: The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev.
  Fact 1.7: On February 26, 1989, between 20,000 and 30,000 people participated in an unsanctioned ecumenical memorial service in Lviv.
  Fact 1.8: The Lviv memorial service marked the anniversary of the death of Taras Shevchenko.
  Fact 1.9: Taras Shevchenko was a 19th century Ukrainian artist and nationalist.
Sentence 2: On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law, and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by Russia ceased operation, and individual republics assumed the central government's role.
  Fact 2.0: On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time.
  Fact 2.1: On the night of December 25, 1991, the Russian tricolor was raised in place of the Soviet flag.
  Fact 2.2: The lowering of the Soviet flag symbolically marked the end of the Soviet Union.
  Fact 2.3: On December 26, 1991, the Council of Republics, the upper chamber of the Union's Supreme Soviet, issued a formal Declaration.
  Fact 2.4: The Declaration recognized that the Soviet Union had ceased to exist as a state and subject of international law.
  Fact 2.5: The Council of Republics voted both itself and the Soviet Union out of existence.
  Fact 2.6: The Council of the Union, the other chamber of the Supreme Soviet, had been unable to work since December 12, 1991.
  Fact 2.7: The Council of the Union became unable to work on December 12, 1991, when the recall of the Russian deputies left it without a quorum.
  Fact 2.8: Yeltsin moved into Gorbachev's former office the day after the Declaration.
  Fact 2.9: The Russian authorities had taken over that suite two days before Yeltsin moved in.
  Fact 2.10: By December 31, 1991, the few remaining Soviet institutions that had not been taken over by Russia ceased operation.
  Fact 2.11: Individual republics assumed the central government's role.

Retrieved items:
<item 1>
2008 Summer Olympics torch relay
Xinhua and CCTV quoted relay spectators who condemned the protests, to a greater extent than most Western media, but did not quote any alternate viewpoints,
providing no coverage of support for the protests by some ordinary citizens in Western countries. It quoted athletes who expressed pride at taking part in the
relays, to a greater extent than Western media, but not those who, like Marie-José Pérec, expressed understanding and support for the protestors. The Beijing
Organising Committee for the Games mentioned the "smiling faces of the elderly, children and the artists on the streets", of cheering and supportive Londoners.
Xinhua said that protesters were "radicals" who "trampled human rights" and whose activities were condemned by "the people of the world who cordially love the
Olympic spirit".
</item 1>

<item 2>
Dissolution of the Soviet Union
On September 30, 1989, thousands of Belorussians, denouncing local leaders, marched through Minsk to demand additional cleanup of the 1986 Chernobyl disaster
site in Ukraine. Up to 15,000 protesters wearing armbands bearing radioactivity symbols and carrying the banned red-and-white Belorussian national flag filed
through torrential rain in defiance of a ban by local authorities. Later, they gathered in the city center near the government's headquarters, where speakers
demanded resignation of Yefrem Sokolov, the republic's Communist Party leader, and called for the evacuation of half a million people from the contaminated
zones.
</item 2>

<item 3>
Dissolution of the Soviet Union
In late February, large public rallies took place in Kiev to protest the election laws, on the eve of the March 26 elections to the USSR Congress of People's
Deputies, and to call for the resignation of the first secretary of the Communist Party of Ukraine, Volodymyr Scherbytsky, lampooned as "the mastodon of
stagnation." The demonstrations coincided with a visit to Ukraine by Soviet President Gorbachev. On February 26, 1989, between 20,000 and 30,000 people
participated in an unsanctioned ecumenical memorial service in Lviv, marking the anniversary of the death of 19th Century Ukrainian artist and nationalist Taras
Shevchenko.
</item 3>

<item 4>
Dissolution of the Soviet Union
In mid-November The Shevchenko Ukrainian Language Society was officially registered. On November 19, 1989, a public gathering in Kiev attracted thousands of
mourners, friends and family to the reburial in Ukraine of three inmates of the infamous Gulag Camp No. 36 in Perm in the Ural Mountains: human-rights activists
Vasyl Stus, Oleksiy Tykhy, and Yuriy Lytvyn. Their remains were reinterred in Baikove Cemetery. On November 26, 1989, a day of prayer and fasting was proclaimed
by Cardinal Myroslav Lubachivsky, thousands of faithful in western Ukraine participated in religious services on the eve of a meeting between Pope John Paul II
and Soviet President Gorbachev. On November 28, 1989, the Ukrainian SSR's Council for Religious Affairs issued a decree allowing Ukrainian Catholic
congregations to register as legal organizations. The decree was proclaimed on December 1, coinciding with a meeting at the Vatican between the pope and the
Soviet president.
</item 4>

<item 5>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 5>

<item 6>
Dissolution of the Soviet Union
This liberalization, however, fostered nationalist movements and ethnic disputes within the Soviet Union. It also led indirectly to the revolutions of 1989, in
which Soviet-imposed communist regimes of the Warsaw Pact were peacefully toppled (Romania excepted), which in turn increased pressure on Gorbachev to introduce
greater democracy and autonomy for the Soviet Union's constituent republics. Under Gorbachev's leadership, the Communist Party of the Soviet Union in 1989
introduced limited competitive elections to a new central legislature, the Congress of People's Deputies (although the ban on other political parties was not
lifted until 1990).
</item 6>

<item 7>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 7>

<item 8>
Josip Broz Tito
Tito's visits to the United States avoided most of the Northeast due to large minorities of Yugoslav emigrants bitter about communism in Yugoslavia. Security
for the state visits was usually high to keep him away from protesters, who would frequently burn the Yugoslav flag. During a visit to the United Nations in the
late 1970s emigrants shouted "Tito murderer" outside his New York hotel, for which he protested to United States authorities.
</item 8>

<item 9>
Dissolution of the Soviet Union
On the night of December 25, 1991, at 7:32 p.m. Moscow time, after Gorbachev left the Kremlin, the Soviet flag was lowered for the last time, and the Russian
tricolor was raised in its place, symbolically marking the end of the Soviet Union. The next day, December 26, 1991, the Council of Republics, the upper chamber
of the Union's Supreme Soviet, issued a formal Declaration recognizing that the Soviet Union had ceased to exist as a state and subject of international law,
and voted both itself and the Soviet Union out of existence (the other chamber of the Supreme Soviet, the Council of the Union, had been unable to work since
December 12, 1991, when the recall of the Russian deputies left it without a quorum). The following day Yeltsin moved into Gorbachev's former office, though the
Russian authorities had taken over the suite two days earlier. By December 31, 1991, the few remaining Soviet institutions that had not been taken over by
Russia ceased operation, and individual republics assumed the central government's role.
</item 9>

<item 10>
Dissolution of the Soviet Union
On December 7, 1989, the Communist Party of Lithuania under the leadership of Algirdas Brazauskas, split from the Communist Party of the Soviet Union and
abandoned its claim to have a constitutional ``leading role ''in politics. A smaller loyalist faction of the Communist Party, headed by hardliner Mykolas
Burokevičius, was established and remained affiliated with the CPSU. However, Lithuania's governing Communist Party was formally independent from Moscow's
control -- a first for Soviet Republics and a political earthquake that prompted Gorbachev to arrange a visit to Lithuania the following month in a futile
attempt to bring the local party back under control. The following year, the Communist Party lost power altogether in multiparty parliamentary elections which
had caused Vytautas Landsbergis to become the first non-Communist president of Lithuania since its forced incorporation into the USSR.
</item 10>
=== END ITEM id=f7e0dd1fa41f08fa ===
