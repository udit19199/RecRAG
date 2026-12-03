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

This file has 1 items.

=== ITEM id=0d6e5bca12298d3a ===
Gold sentences and facts:
Sentence 0: One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
  Fact 0.0: One key measure is the real median level.
  Fact 0.1: The real median level means half of households have income above that level.
  Fact 0.2: The real median level means half of households have income below that level.
  Fact 0.3: The real median level is adjusted for inflation.
  Fact 0.4: According to the Census, the real median level was $59,039 in 2016.
  Fact 0.5: The real median level of $59,039 in 2016 was a record high.
  Fact 0.6: The real median level's two-year percentage increase was the largest two-year percentage increase on record.
Sentence 1: The Feminine Mystique is a book written by Betty Friedan which is widely credited with sparking the beginning of second - wave feminism in the United States. It was published on February 19, 1963 by W.W. Norton.
  Fact 1.0: The Feminine Mystique is a book written by Betty Friedan.
  Fact 1.1: The Feminine Mystique is widely credited with sparking the beginning of second-wave feminism in the United States.
  Fact 1.2: The Feminine Mystique was published on February 19, 1963.
  Fact 1.3: The Feminine Mystique was published by W.W. Norton.
Sentence 2: Betty Friedan ( February 4, 1921 – February 4, 2006) was an American feminist writer and activist. A leading figure in the women's movement in the United States, her 1963 book The Feminine Mystique is often credited with sparking the second wave of American feminism in the 20th century. In 1966, Friedan co-founded and was elected the first president of the National Organization for Women (NOW), which aimed to bring women "into the mainstream of American society now [in] fully equal partnership with men."
  Fact 2.0: Betty Friedan lived from February 4, 1921 to February 4, 2006.
  Fact 2.1: Betty Friedan was an American feminist writer.
  Fact 2.2: Betty Friedan was an American activist.
  Fact 2.3: Betty Friedan was a leading figure in the women's movement in the United States.
  Fact 2.4: Betty Friedan's 1963 book The Feminine Mystique is often credited with sparking the second wave of American feminism in the 20th century.
  Fact 2.5: In 1966, Betty Friedan co-founded the National Organization for Women (NOW).
  Fact 2.6: In 1966, Betty Friedan was elected the first president of NOW.
  Fact 2.7: NOW aimed to bring women "into the mainstream of American society now [in] fully equal partnership with men."

Retrieved items:
<item 1>
Solidarity tax on wealth
The solidarity tax on wealth ( or ISF) was an annual direct wealth tax on those in France having assets in excess of €1,300,000 (since 2011). It was one of the
Socialist Party's 1981 electoral program's measures, 110 Propositions for France. First named IGF ("Impôt sur les Grandes Fortunes"), it was abolished in 1986
by Jacques Chirac's right-wing government, but re-established in 1988 as ISF in slightly different terms after François Mitterrand's re-election.
</item 1>

<item 2>
Alexandre Martin
Alexandre Martin (27 April 1815 – 28 May 1895), nicknamed Albert l'Ouvrier ("Albert the Worker"), was a French socialist statesman of the French Second
Republic. He was the first member of the industrial working class to be in French government.
</item 2>

<item 3>
Milady de Winter
Milady de Winter, often referred to as simply Milady, is a fictional character in the novel "The Three Musketeers" (1844) by Alexandre Dumas, père, set in 1625
France. She is a spy for Cardinal Richelieu and is one of the dominant antagonists of the story. Her role in the first part of the book is to seduce the English
Prime Minister, the Duke of Buckingham, who is also the secret lover of Queen Anne of France. Hoping to blackmail the Queen, Richelieu orders Milady to steal
two diamonds from a set of matched studs given to Buckingham by the Queen, which were a gift to her from her husband, King Louis XIII. Thwarted by d'Artagnan
and the other musketeers, Milady's opposition of d'Artagnan carries much of the second half of the novel.
</item 3>

<item 4>
Melville J. Herskovits
Melville Jean Herskovits (September 10, 1895 – February 25, 1963) was an American anthropologist who helped establish African and African-American studies in
American academia. He is known for exploring the cultural continuity from African cultures as expressed in African-American communities. He worked with his wife
Frances (Shapiro) Herskovits, also an anthropologist, in the field in South America, the Caribbean and Africa. They jointly wrote several books and monographs
together.
</item 4>

<item 5>
Gladys Bronwyn Stern
Gladys Bronwyn Stern or GB Stern (17 June 1890 – 20 September 1973), born Gladys "Bertha" Stern in London, England, wrote many novels, short stories, plays,
memoirs, biographies and literary criticism.
</item 5>

<item 6>
Economic inequality
In many countries, there is a Gender pay gap in favor of males in the labor market. Several factors other than discrimination may contribute to this gap. On
average, women are more likely than men to consider factors other than pay when looking for work, and may be less willing to travel or relocate. Thomas Sowell,
in his book Knowledge and Decisions, claims that this difference is due to women not taking jobs due to marriage or pregnancy, but income studies show that that
does not explain the entire difference. A U.S. Census's report stated that in US once other factors are accounted for there is still a difference in earnings
between women and men. The income gap in other countries ranges from 53% in Botswana to -40% in Bahrain.
</item 6>

<item 7>
Identity (social science)
"Crafting a positive sense of self at work is more challenging when one's work is considered "dirty" by societal standards" (Tracy & Scott 2006, p. 7). "In
other words, doing taint management is not just about allowing the employee to feel good in that job. "If employees must navigate discourses that question the
viability of their work, and/ or experience obstacles in managing taint through transforming dirty work into a badge of honor, it is likely they will find
blaming the client to be an efficacious route in affirming their identity" (Tracy & Scott 2006, p. 33).
</item 7>

<item 8>
To Kill a Mockingbird
Born in 1926, Harper Lee grew up in the Southern town of Monroeville, Alabama, where she became close friends with soon-to-be famous writer Truman Capote. She
attended Huntingdon College in Montgomery (1944–45), and then studied law at the University of Alabama (1945–49). While attending college, she wrote for campus
literary magazines: Huntress at Huntingdon and the humor magazine Rammer Jammer at the University of Alabama. At both colleges, she wrote short stories and
other works about racial injustice, a rarely mentioned topic on such campuses at the time. In 1950, Lee moved to New York City, where she worked as a
reservation clerk for British Overseas Airways Corporation; there, she began writing a collection of essays and short stories about people in Monroeville.
Hoping to be published, Lee presented her writing in 1957 to a literary agent recommended by Capote. An editor at J. B. Lippincott , who bought the manuscript,
advised her to quit the airline and concentrate on writing. Donations from friends allowed her to write uninterrupted for a year.
</item 8>

<item 9>
Claudia Rankine
Claudia Rankine (; born 1963) is a poet, essayist, playwright, and the editor of several anthologies. She is the author of five volumes of poetry, two plays,
and various essays.
</item 9>

<item 10>
Louis Dubrau
The daughter of Catherine Desmedt, a native of Belgium, and She was born in Brussels. Her father, a native of the Lorraine region of France, committed suicide
when she was two years old. She was educated at the Sorbonne and the Collège de France in Paris. She published her first poem in 1934 in the literary magazine
"Le Thyrse" under the name Louis Dubrau. She wrote under a masculine name to avoid any bias of the critics towards women; Dubrau was the name of her father's
mother. In 1935, she married Fernand Janson.
</item 10>

<item 11>
Elaine H. Kim
Elaine H. Kim is a writer, editor and professor in Asian American Studies at the University of California, Berkeley. Some of her books are "Dangerous Women:
Gender and Korean Nationalism" (co-editor with Chungmoo Choi); "Making More Waves: New Writing by Asian American Women" (co-editor with Lilia V. Villanueva and
Asian Women United of California); and "East to America: Korean-American Life Stories" (co-editor with Eui-Young Yu). Kim has also produced several videos about
Asian American women.
</item 11>

<item 12>
Histoire de ma vie
From 1838 to 1960, all the editions of the memoirs were derived from the bowdlerized editions produced in German and French in the early nineteenth century.
Arthur Machen used one of these inaccurate versions for his English translation published in 1894 which remained the standard English edition for many years.
</item 12>

<item 13>
Jean Duvignaud
Jean Duvignaud (22 February 1921 – 17 February 2007) was a French novelist, sociologist and anthropologist. He was born in La Rochelle, Charente-Maritime, on
February 22, 1921.
</item 13>

<item 14>
Eugene Paul Nassar
Eugene Paul Nassar (20 June 1935 - 7 April 2017), was Professor of English Emeritus of Utica College, Utica, New York, the author of several books of literary
criticism in the close analysis tradition of his teachers, John Crowe Ransom at Kenyon College, Christopher Ricks at Oxford University, Arthur Mizener of
Cornell University, and his critical model and mentor, Cleanth Brooks. He wrote long studies of the figural images in Wallace Stevens, the lyric passages in The
Cantos of Ezra Pound, and of Hart Crane’s The Bridge, along with numerous essays in criticism of poems, drama and fiction. He also edited an anthology of the
illustrations to Dante’s “Inferno,” various essays in sociological criticism, essays and reviews in many journals, and several books. He held the Rhodes
Scholarship and a Fellowship from the National Endowment for the Humanities. Professor Nassar wrote a memoir of growing up in a Lebanese Christian family in the
Italian-American neighborhood of East Utica, NY, entitled "Wind of the Land". Dr. Nassar was founder and former Director of the Ethnic Heritage Studies Center
at Utica College.
</item 14>

<item 15>
Dagmar Dolby
Dagmar Dolby is the widow of the surround sound pioneer Ray Dolby, who died in 2013. According to "Forbes", she has a net worth of $4.1 billion in January 2018.
</item 15>

<item 16>
Age of Enlightenment
Francesco Algarotti, writing for a growing female audience, published Il Newtonianism per le dame, which was a tremendously popular work and was translated from
Italian into English by Elizabeth Carter. A similar introduction to Newtonianism for women was produced by Henry Pembarton. His A View of Sir Isaac Newton's
Philosophy was published by subscription. Extant records of subscribers show that women from a wide range of social standings purchased the book, indicating the
growing number of scientifically inclined female readers among the middling class. During the Enlightenment, women also began producing popular scientific works
themselves. Sarah Trimmer wrote a successful natural history textbook for children titled The Easy Introduction to the Knowledge of Nature (1782), which was
published for many years after in eleven editions.
</item 16>

<item 17>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 17>

<item 18>
Age of Enlightenment
The first significant work that expressed scientific theory and knowledge expressly for the laity, in the vernacular, and with the entertainment of readers in
mind, was Bernard de Fontenelle's Conversations on the Plurality of Worlds (1686). The book was produced specifically for women with an interest in scientific
writing and inspired a variety of similar works. These popular works were written in a discursive style, which was laid out much more clearly for the reader
than the complicated articles, treatises, and books published by the academies and scientists. Charles Leadbetter's Astronomy (1727) was advertised as "a Work
entirely New" that would include "short and easie  [sic] Rules and Astronomical Tables." The first French introduction to Newtonianism and the Principia was
Eléments de la philosophie de Newton, published by Voltaire in 1738. Émilie du Châtelet's translation of the Principia, published after her death in 1756, also
helped to spread Newton's theories beyond scientific academies and the university.
</item 18>

<item 19>
Edmund Burke
The most famous passage in Burke's Reflections was his description of the events of 5–6 October 1789 and the part of Marie-Antoinette in them. Burke's account
differs little from modern historians who have used primary sources. His use of flowery language to describe it, however, provoked both praise and criticism.
Philip Francis wrote to Burke saying that what he wrote of Marie-Antoinette was "pure foppery". Edward Gibbon, however, reacted differently: "I adore his
chivalry". Burke was informed by an Englishman who had talked with the Duchesse de Biron, that when Marie-Antoinette was reading the passage, she burst into
tears and took considerable time to finish reading it. Price had rejoiced that the French king had been "led in triumph" during the October Days, but to Burke
this symbolised the opposing revolutionary sentiment of the Jacobins and the natural sentiments of those who shared his own view with horror—that the ungallant
assault on Marie-Antoinette—was a cowardly attack on a defenceless woman.
</item 19>

<item 20>
Diana E. H. Russell
Diana E. H. Russell (born 6 November 1938) is a feminist writer and activist. Born and raised in Cape Town, South Africa, she moved to England in 1957, and then
to the United States in 1961. For the past 45 years she has been engaged in research on sexual violence against women and girls. She has written numerous books
and articles on rape, including marital rape, femicide, incest, misogynist murders of women, and pornography. For "The Secret Trauma", she was co-recipient of
the 1986 C. Wright Mills Award. She was also the recipient of the 2001 Humanist Heroine Award from the American Humanist Association. She was also an organizer
of the First International Tribunal on Crimes against Women, in Brussels in March 1976.
</item 20>

<item 21>
The Homo Handbook
The Homo Handbook: Getting in Touch with Your Inner Homo: A Survival Guide for Lesbians and Gay Men was published in 1996 by Simon & Schuster's Fireside Books
imprint. Written by comedian Judy Carter, the self-help book for the LGBTQ community won the Lambda Literary Award for Best Humor Book at the 9th Lambda
Literary Awards. The book is a comedic guidebook that addresses issues such as coming out, dating, and dealing with discrimination.
</item 21>

<item 22>
Frances E. Allen
Frances Elizabeth "Fran" Allen (born August 4, 1932) is an American computer scientist and pioneer in the field of optimizing compilers. Allen was the first
female IBM Fellow and in 2006 became the first woman to win the Turing Award. Her achievements include seminal work in compilers, program optimization, and
parallelization. Since 2002, she has been a Fellow Emerita from IBM.
</item 22>

<item 23>
Klaus Mehnert
Klaus Mehnert (October 10, 1906, Moscow, Russia – January 2, 1984, Freudenstadt, Germany) was a globetrotting German political scientist and a journalist. As a
scholar, he was a prolific author; as a journalist, he practiced in the USSR as a correspondent, in China as a publisher, and in Germany. He was a professor at
two American universities before World War II. In the late 1970s he authored several books on recent youth led political movements (youth movements) in various
Western countries.
</item 23>

<item 24>
Suicide
In the Eastern Mediterranean, suicide rates are nearly equivalent between males and females. The highest rate of female suicide is found in South Korea at 22
per 100,000, with high rates in South-East Asia and the Western Pacific generally.A number of reviews have found an increased risk of suicide among transgender,
lesbian, gay, and bisexual people. Among transgender persons rates of attempted suicide are about 40% compared to a general population rate of 5%. This is
believed to in part be due to  social stigmatisation.
</item 24>

<item 25>
Jacques Duchaussoy
Jacques Duchaussoy is a French author of books on religion and literature. Among his works are "Bacon, Shakespeare ou Saint-Germain" (1962), a non-fiction book
that discussed the possibility of Francis Bacon ghost writing for Shakespeare and Cervantes; "Le Bestiaire divin ou la Symbolique des animaux" (1993, ); and "La
tradition primordiale dans les religions" (1990, ). He also wrote for the magazine "Atlantis.
</item 25>

<item 26>
Betty Friedan
Betty Friedan ( February 4, 1921 – February 4, 2006) was an American feminist writer and activist. A leading figure in the women's movement in the United
States, her 1963 book The Feminine Mystique is often credited with sparking the second wave of American feminism in the 20th century. In 1966, Friedan
co-founded and was elected the first president of the National Organization for Women (NOW), which aimed to bring women "into the mainstream of American society
now [in] fully equal partnership with men."
</item 26>

<item 27>
Women's suffrage
Women's political status without the vote was promoted by the National Council of Women of Canada from 1894 to 1918. It promoted a vision of ``transcendent
citizenship ''for women. The ballot was not needed, for citizenship was to be exercised through personal influence and moral suasion, through the election of
men with strong moral character, and through raising public - spirited sons. The National Council position was integrated into its nation - building program
that sought to uphold Canada as a White settler nation. While the women's suffrage movement was important for extending the political rights of White women, it
was also authorized through race - based arguments that linked White women's enfranchisement to the need to protect the nation from`` racial degeneration.''
</item 27>

<item 28>
Norma K. Hemming
Norma Kathleen Hemming (born September 1928 in Ilford, Essex, London, England – d. 4 July 1960 in Melbourne, Australia) was a British-Australian writer of
science fiction and romance novels. She was Australia's first significant female science fiction writer. As N. K. Hemming published twenty stories in the 1950s,
and also wrote and appeared in a series of plays that were performed at Australian science fiction conventions. Under the name Nerina Hilliard, she also wrote 8
romance novels for Mills & Boon. She is now commemorated by the Australian Science Fiction Foundation through the Norma K. Hemming Award, inaugurated at the
World Science Fiction Convention in Melbourne in September 2010.
</item 28>

<item 29>
Household income in the United States
One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the
Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
</item 29>

<item 30>
Martha Stewart
On October 19, 1999, Martha Stewart Living Omnimedia went public on the New York Stock Exchange under the ticker symbol MSO. The initial public offering was set
at $18 per share, and rallied to $38 by the end of trading, making Stewart a billionaire on paper and the first female, self-made billionaire in the U.S. The
stock price slowly went down to $16 per share by February 2002. Stewart was then and continues to be the majority shareholder, commanding 96% control of voting
power in the company.
</item 30>

<item 31>
The Journal of Men's Studies
The Journal of Men's Studies (abbreviated JMS) is a peer-reviewed journal established in 1992 as the first published by Men's Studies Press. As of 2015 the
journal is published by Sage Publications.
</item 31>

<item 32>
Anne-Antoinette Diderot
Anne-Antoinette Diderot (born Anne-Antoinette Champion 22 February 1710 – 10 April 1796) was the wife of the pioneer encyclopedist Denis Diderot and the mother
of his only surviving child, Marie-Angélique Diderot (1753–1824).
</item 32>

<item 33>
Friedrich Hayek
During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding
presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of
Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked
as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US
Federal Reserve.
</item 33>

<item 34>
Darko Suvin
He is best known for several major works of criticism and literary history devoted to science fiction. He was editor of "Science-Fiction Studies" (later
respelled as "Science Fiction Studies") from 1973 to 1980. After his retirement from McGill in 1999, he has lived in Lucca, Italy. He is a Fellow of the Royal
Society of Canada (Academy of Humanities and Social Sciences).
</item 34>

<item 35>
The Thinker
The Thinker () is a bronze sculpture by Auguste Rodin, usually placed on a stone pedestal. The work shows a nude male figure of heroic size sitting on a rock
with his chin resting on one hand as though deep in thought, often used as an image to represent philosophy. There are about 28 full-sized castings, in which
the figure is about 186 cm high, though not all were made during Rodin's lifetime and under his supervision. There are various other versions, as well, several
in plaster, and studies and posthumous castings exist in a range of sizes. Rodin first conceived the figure as part of his work "The Gates of Hell" commissioned
in 1880, but the first of the familiar monumental bronze castings did not appear until 1904.
</item 35>

<item 36>
Frieda Robscheit-Robbins
Frieda S. Robscheit-Robbins (8 June 1888 – 18 December 1973) was a German-born American pathologist who worked closely with George Hoyt Whipple, conducting
research into the use of liver tissue in treatment of pernicious anaemia, co-authoring 21 papers between 1925 and 1930. Whipple received a Nobel Prize in 1934
in recognition of this work, but Robscheit-Robbins was not recognized in this award, although Whipple did share the prize money with her. Had she won the Nobel
Prize alongside Whipple, Robscheit-Robbins would have been the second woman after Marie Curie to win the prestigious international award, and the first American
woman to do so.
</item 36>

<item 37>
Linda Rampell
Linda Rampell, born 5 December 1971, in Stockholm, Sweden, is a Swedish design theorist, critic, lecturer and author. She holds a Ph.D. at Lund University. In
her Ph.D. thesis she deconstructs the modernist discourse of nationalist design in Sweden. In her postdoctoral research project "Homo Capitalistes", she
concludes that ”the only ism after postmodernism is consumerism”, and that the postmodern condition has become a "shopmodern condition", in which aesthetics and
economics have merged into "aesthetonomics", which defines an economy of seeing evaluating how much a being is worth. Rampell is a member of International
Association of Art Critics (AICA) and has written articles, essays and books on the subject design theory.
</item 37>

<item 38>
Gone Girl (novel)
When Nick and Amy both lose their jobs in New York, they relocate to Nick's hometown in Missouri to help take care of Nick's sick mother. This causes their
marriage to take a turn -- Amy loved their life in New York and hates living in the midwest, and she soon begins to resent Nick for making her move to his
hometown.
</item 38>

<item 39>
Albert Métin
Emile Albert Métin (28 January 1871 – 16 August 1918) was a French professor of history and geography, a prolific author and a politician who was twice Minister
of Labor and Social Welfare.
</item 39>

<item 40>
La Douleur
La Douleur "(War: A Memoir)" is a semi-autobiographical work by Marguerite Duras published in 1985 but drawn from diaries that she had written during World War
II. It is a collection of six texts recounting a mix of her experiences of the Nazi Occupation of France, with fictional details. She said she had "forgotten"
ever writing the diary in which she recorded her wartime experiences, but most critics believe that to be a deliberate attempt to confuse autobiography and
fiction. Duras' work is often cited as part of the Nouveau Roman movement which tried to redefine traditional ideas about set categories of books, fiction,
non-fiction, biography, autobiography, etc.
</item 40>

<item 41>
Construction
In 2010 a salary survey revealed the differences in remuneration between different roles, sectors and locations in the construction and built environment
industry. The results showed that areas of particularly strong growth in the construction industry, such as the Middle East, yield higher average salaries than
in the UK for example. The average earning for a professional in the construction industry in the Middle East, across all sectors, job types and levels of
experience, is £42,090, compared to £26,719 in the UK. This trend is not necessarily due to the fact that more affluent roles are available, however, as
architects with 14 or more years experience working in the Middle East earn on average £43,389 per annum, compared to £40,000 in the UK. Some construction
workers in the US/Canada have made more than $100,000 annually, depending on their trade.
</item 41>

<item 42>
Southampton
In January 2007, the average annual salary in the city was £22,267. This was £1,700 lower than the national average and £3,800 less than the average for the
South East.
</item 42>

<item 43>
Suzanne Legrand
Suzanne Legrand is a French actress, musical theater performer and writer. Her career started on French TV with the series by in which she played the part of
the youngest daughter. Since then she has played in many television series, movies, theater plays and musicals, in France and in the US. She has received
several awards in international film festivals for her performance in La pisseuse ("Desperate") which she also wrote and directed with Frederic Benzaquen.
</item 43>

<item 44>
Mary Birdsall
Mary B. Thistlethwaite Birdsall (1828–1894) was born in Pennsylvania to English immigrants. She grew up on a farm near Richmond, Indiana, where she married
Thomas Birdsall in 1848. They had three sons together. She was a journalist, a suffragist, and a temperance worker. She began her journalism career as the
woman's editor at the "Indiana Farmer" newspaper. For about five years she owned "The Lily", a newspaper for women, which she purchased from suffragist Amelia
Bloomer in 1854. She helped organize the second women's rights convention in Indiana. At that Indiana Convention in 1852, she was elected to be secretary for
the newly formed Indiana Woman's Suffrage Association (IWSA), eventually becoming president of the organization. Birdsall was a vice-president at the fourth
National Women's Rights Convention in Cleveland, Ohio, in 1853. She was among the first three women to address the Indiana legislature to present the 1859
Women's Rights Petition, speaking for a half-hour in support of women's suffrage.
</item 44>

<item 45>
An Essay on the History of Civil Society
An Essay on the History of Civil Society is a book by the Scottish Enlightenment philosopher Adam Ferguson, first published in 1767. The "Essay" established
Ferguson's reputation in Britain and throughout Europe.
</item 45>

<item 46>
Friedrich Hayek
From 1962 until his retirement in 1968, he was a professor at the University of Freiburg, West Germany, where he began work on his next book, Law, Legislation
and Liberty. Hayek regarded his years at Freiburg as "very fruitful". Following his retirement, Hayek spent a year as a visiting professor of philosophy at the
University of California, Los Angeles, where he continued work on Law, Legislation and Liberty, teaching a graduate seminar by the same name and another on the
philosophy of social science. Primary drafts of the book were completed by 1970, but Hayek chose to rework his drafts and finally brought the book to
publication in three volumes in 1973, 1976 and 1979.
</item 46>

<item 47>
History of economic thought
Milton Friedman (1912 -- 2006) of the Chicago School of Economics is one of the most influential economists of the late 20th, century, receiving the Nobel Prize
in Economics in 1976. He is known for A Monetary History of the United States (1963), in which he argued that the Great Depression was caused by the policies of
the Federal Reserve. Friedman argues that laissez - faire government policy is more desirable than government intervention in the economy. Governments should
aim for a neutral monetary policy oriented toward long - run economic growth, by gradual expansion of the money supply. He advocates the quantity theory of
money, that general prices are determined by money. Therefore, active monetary (e.g. easy credit) or fiscal (e.g. tax and spend) policy can have unintended
negative effects. In Capitalism and Freedom (1962), Friedman wrote:
</item 47>

<item 48>
Julia Roberts
Her films have collectively brought box office receipts of over US $2.8 billion, making her one of the most successful actresses in terms of box office
receipts. Her most successful films include Mystic Pizza (1988), Steel Magnolias (1989), Pretty Woman (1990), Sleeping with the Enemy (1991), The Pelican Brief
(1993), My Best Friend's Wedding (1997), Notting Hill (1999), Runaway Bride (1999), Ocean's Eleven (2001), Ocean's Twelve (2004), Charlie Wilson's War (2007),
Valentine's Day (2010), Eat Pray Love (2010), Money Monster (2016), and Wonder (2017). Roberts was nominated for the Primetime Emmy Award for Outstanding
Supporting Actress in a Limited Series or Movie for her performance in the HBO television film The Normal Heart (2014).
</item 48>

<item 49>
Full employment
The 20th century British economist William Beveridge stated that an unemployment rate of 3% was full employment. For the United States, economist William T.
Dickens found that full - employment unemployment rate varied a lot over time but equaled about 5.5 percent of the civilian labor force during the 2000s.
Recently, economists have emphasized the idea that full employment represents a ``range ''of possible unemployment rates. For example, in 1999, in the United
States, the Organisation for Economic Co-operation and Development (OECD) gives an estimate of the`` full - employment unemployment rate'' of 4 to 6.4%. This is
the estimated unemployment rate at full employment, plus & minus the standard error of the estimate.
</item 49>

<item 50>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 50>

<item 51>
Sophia (robot)
If she applied for citizenship as a human she would n't get it. ''In December 2017, Sophia's creator David Hanson said in an interview that Sophia will use her
citizenship to advocate for women's rights in her now country of citizenship; Newsweek criticized that`` What (Hanson) means, exactly, is unclear ''..
</item 51>

<item 52>
United States House of Representatives
As of December 2014, the annual salary of each Representative is $174,000. The Speaker of the House and the Majority and Minority Leaders earn more: $223,500
for the Speaker and $193,400 for their party leaders (the same as Senate leaders). A cost - of - living - adjustment (COLA) increase takes effect annually
unless Congress votes to not accept it. Congress sets members' salaries; however, the Twenty - seventh Amendment to the United States Constitution prohibits a
change in salary (but not COLA) from taking effect until after the next election of the whole House. Representatives are eligible for retirement benefits after
serving for five years. Outside pay is limited to 15% of congressional pay, and certain types of income involving a fiduciary responsibility or personal
endorsement are prohibited.
</item 52>

<item 53>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 53>

<item 54>
Milwaukee
The median income for a household in the city is $32,216, and the median income for a family is $37,879. Males have a median income of $32,244 versus $26,013
for females. The per capita income for the city is $16,181. 21.3% of the population and 17.4% of families are below the poverty line. In 2010, rent increased an
averaged 3% for home renters in Milwaukee. Out of the total population, 31.6% of those under the age of 18 and 11.0% of those 65 and older are living below the
poverty line.
</item 54>

<item 55>
Roy MacSkimming
Born in Ottawa, Ontario and educated at the University of Toronto, MacSkimming broke into book publishing in 1964 at Clarke, Irwin and later co-founded New
Press, one of Canada's leading small presses of the 1970s. He has been books editor and literary columnist at "The Toronto Star", and has contributed to a
number of newspapers and periodicals, including "The Globe and Mail", "The Ottawa Citizen", "Maclean's" and "Saturday Night". MacSkimming has served as
publishing officer with the Canada Council for the Arts, and policy director of the Association of Canadian Publishers.
</item 55>

<item 56>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 56>

<item 57>
George Wickham
George Wickham Gender Male Occupation Officer in Colonel Forster's regiment. Income Less than 100 pounds a year. Family Spouse (s) Lydia Bennet Romantic
interest (s) Georgiana Darcy Elizabeth Bennet Mary King
</item 57>

<item 58>
Jean Grossholtz
Thelma Jean Grossholtz (born April 17, 1929) "Professor Emeritus of Politics and Women's Studies" at Mount Holyoke College in South Hadley, Massachusetts. Jean
is a feminist-activist whose dedication and expertise on social justice issues—poverty, water, food, and the effects of globalization, to name a few—have made
her a legend on the Mount Holyoke campus, in the Pioneer Valley of Massachusetts where she resides, and beyond.
</item 58>

<item 59>
David Markson
David Merrill Markson (December 20, 1927 – c. June 4, 2010) was an American novelist. He was the author of several postmodern novels, including "Springer's
Progress", "Wittgenstein's Mistress", and "Reader's Block". His final book, "The Last Novel", published in 2007, was called "a real tour de force" by "The New
York Times".
</item 59>

<item 60>
Human sex ratio
In a study around 2002, the natural sex ratio at birth was estimated to be close to 1.06 males / female. Some scholars suggest that countries considered to have
significant practices of prenatal sex - selection are those with birth sex ratios of 108 and above (selection against females) and 102 and below (selection
against males). This assumption has been questioned by some scholars.
</item 60>

<item 61>
Florence Meyer
She was born in New York City, the eldest daughter of Eugene Meyer (1875–1959), future publisher of the Washington Post, and Agnes Elizabeth (Ernst) Meyer
(1887–1970). Her younger sister was the future Washington Post publisher Katharine Graham. Her father was Jewish and her mother was Lutheran, from a family of
German descent. Along with her four siblings, she was baptized as a Lutheran but attended an Episcopal church.
</item 61>

<item 62>
Linda Greenhouse
Linda Joyce Greenhouse (born January 9, 1947) is the Knight Distinguished Journalist in Residence and Joseph M. Goldstein Lecturer in Law at Yale Law School.
She is a Pulitzer Prize-winning reporter who covered the United States Supreme Court for nearly three decades for "The New York Times". She is President of the
American Philosophical Society (since 2017), and a member of the Phi Beta Kappa Senate.
</item 62>

<item 63>
History of taxation in the United States
Congress enacted an income tax in October 1913 as part of the Revenue Act of 1913, levying a 1% tax on net personal incomes above $3,000, with a 6% surtax on
incomes above $500,000. By 1918, the top rate of the income tax was increased to 77% (on income over $1,000,000, equivalent of 15,300,000 in 2012 dollars) to
finance World War I. The average rate for the rich however, was only 15%. The top marginal tax rate was reduced to 58% in 1922, to 25% in 1925 and finally to
24% in 1929. In 1932 the top marginal tax rate was increased to 63% during the Great Depression and steadily increased, reaching 94% (on all income over
$200,000, equivalent of 2,500,000 in 2012 dollars) in 1945. During World War II, Congress introduced payroll withholding and quarterly tax payments.
</item 63>

<item 64>
Hans Münstermann
Hans Münstermann (born 1947 in Arnhem) is a Dutch novelist, writer of almost a dozen novels. About half of them form a generational novel sequence that follows
the life of a baby boomer named Andreas Klein, the son of a Dutch mother and a German man. His 2006 novel, "De Bekoring", the fifth in that series, won the AKO
Literatuurprijs in 2006; the sixth, "Ik kom je halen als het zomer is", was published in 2010. Münstermann has a doctorate in theatrical studies and has worked
at an academy in Maastricht since the 1980s, and from 1990 to 1995 he was a coordinator in actor training. He has also written a number of novels together with
Jacques Hendrikx, under the pseudonym Jan Tetteroo.
</item 64>

<item 65>
The Democratic Paradox
The Democratic Paradox is a collection of essays by the Belgian political theorist Chantal Mouffe, published in 2000 by Verso Books. The essays offer further
discussion of the concept of radical democracy that Mouffe explored in "Hegemony and Socialist Strategy", co-authored by Ernesto Laclau. In this collection,
Mouffe deals with the specific conflicts between the post-Marxist democratic theory that she and Laclau theorized in "Hegemony and Socialist Strategy" and the
competing democratic theories proposed by Jürgen Habermas and John Rawls. Verso's UK blog characterizes "The Democratic Paradox" as Mouffe's most accessible
review of her perspectives on radical democracy.
</item 65>

<item 66>
The Feminine Mystique
The Feminine Mystique is a book written by Betty Friedan which is widely credited with sparking the beginning of second - wave feminism in the United States. It
was published on February 19, 1963 by W.W. Norton.
</item 66>

<item 67>
Megan McCafferty
Megan Fitzmorris McCafferty (born 1973) is an American author known for "The New York Times" bestselling Jessica Darling series of young adult novels published
between 2001 and 2009. McCafferty gained international attention in 2006 when novelist Kaavya Viswanathan was accused of plagiarizing the first two Jessica
Darling novels.
</item 67>

<item 68>
Demographics of New Zealand
Age structure 0 -- 14 years 19.6% 15 -- 64 years 65.5% 65 and over 14.9% Sex ratio Total 0.97 males / female Under 15 1.05 males / female 15 -- 64 years 0.97
males / female 65 and over 0.87 males / female Nationality Nationality New Zealander Major ethnic European 74.0% Minor ethnic Māori 14.9% Asian 11.8% Pacific
peoples 7.4% Language Official English 96.1% Māori 3.7% New Zealand Sign Language 0.5%
</item 68>

<item 69>
Memoirs of a Geisha
Memoirs of a Geisha is a historical novel by American author Arthur Golden, published in 1997. The novel, told in first person perspective, tells the story of a
fictional geisha working in Kyoto, Japan, before and after World War II.
</item 69>

<item 70>
Andrew Szanton
A 1985 graduate of Princeton University, Andrew Szanton worked for several years as an oral historian for the Smithsonian Institution before becoming an author.
It was through the Smithsonian that Szanton first encountered the Hungarian-American Eugene Wigner, a famously modest man who had always resisted entreaties to
write his memoirs. Reminded of his own mortality by the raft of old friends and colleagues dying, Dr. Wigner agreed to write his memoir, with Szanton assisting.
The result was "The Recollections of Eugene P. Wigner".
</item 70>

<item 71>
Identity (social science)
The implications are multiple as various research traditions are now[when?] heavily utilizing the lens of identity to examine phenomena.[citation needed] One
implication of identity and of identity construction can be seen in occupational settings. This becomes increasing challenging in stigmatized jobs or "dirty
work" (Hughes, 1951). Tracy and Trethewey (2005) state that "individuals gravitate toward and turn away from particular jobs depending in part, on the extent to
which they validate a "preferred organizational self" (Tracy & Tretheway 2005, p. 169). Some jobs carry different stigmas or acclaims. In her analysis Tracy
uses the example of correctional officers trying to shake the stigma of "glorified maids" (Tracy & Tretheway 2005). "The process by which people arrive at
justifications of and values for various occupational choices." Among these are workplace satisfaction and overall quality of life (Tracy & Scott 2006, p. 33).
People in these types of jobs are forced to find ways in order to create an identity they can live with.
</item 71>

<item 72>
Society of Communist Czechoslovakia
Czechoslovakia, of all the East European countries, entered the postwar era with a relatively balanced social structure and an equitable distribution of
resources. Despite some poverty, overall it was a country of relatively well-off workers, small-scale producers, farmers, and a substantial middle class. Nearly
half the population was in the middle-income bracket. Ironically, perhaps, it was balanced and relatively prosperous Czechoslovakia that carried nationalization
and income redistribution further than any other East European country. By the mid-1960s, the complaint was that leveling had gone too far. Earning
differentials between blue-collar and white-collar workers were lower than in any other country in Eastern Europe. Further, equitable income distribution was
combined in the late 1970s with relative prosperity. Along with East Germany and Hungary, Czechoslovakia enjoyed one of the highest standards of living of any
of the Warsaw Pact countries through the 1980s.
</item 72>

<item 73>
Helen Epstein (HIV/AIDS journalist)
Helen Epstein (born 1961) is an American writer, molecular biologist, and independent consultant specializing in public health in developing countries. She has
conducted research on reproductive health and AIDS in Africa for such organizations as the Rockefeller Foundation, the Population Council, and Human Rights
Watch, and her articles have appeared in "The New York Review of Books", "The New York Times Magazine", "Granta Magazine", and many other publications. Her
research interests include the right to health care in developing countries and the relationship between poverty and health in industrialized countries.
</item 73>

<item 74>
Maria Goranova
Maria Goranova (Bulgarian: Мария Горанова) is an associate professor of management at the University of Wisconsin Milwaukee. She conducts research on
shareholder empowerment and activism, corporate governance, and corporate strategy. She serves on the editorial board of Journal of Management, and is a member
of the Academy of Management, International Association for Business and Society, and Strategic Management Society. Her research has been published in a number
of leading journals including Strategic Management Journal, Organization Science, Academy of Management Perspectives, Journal of Business Research, and Academy
of Management Proceedings. She is also recipient of Distinguished Paper and Best Reviewer Awards from the Academy of Management.
</item 74>

<item 75>
Beyoncé
A self-described "modern-day feminist", Beyoncé creates songs that are often characterized by themes of love, relationships, and monogamy, as well as female
sexuality and empowerment. On stage, her dynamic, highly choreographed performances have led to critics hailing her as one of the best entertainers in
contemporary popular music. Throughout a career spanning 19 years, she has sold over 118 million records as a solo artist, and a further 60 million with
Destiny's Child, making her one of the best-selling music artists of all time. She has won 20 Grammy Awards and is the most nominated woman in the award's
history. The Recording Industry Association of America recognized her as the Top Certified Artist in America during the 2000s decade. In 2009, Billboard named
her the Top Radio Songs Artist of the Decade, the Top Female Artist of the 2000s and their Artist of the Millennium in 2011. Time listed her among the 100 most
influential people in the world in 2013 and 2014. Forbes magazine also listed her as the most powerful female musician of 2015.
</item 75>

<item 76>
La Religieuse (novel)
La Religieuse (The Nun or "Memoirs of a Nun") is an 18th-century French novel by Denis Diderot. Completed in about 1780, the work was not published until 1796,
after Diderot's death.
</item 76>

<item 77>
David Means
David Means (born October 17, 1961) is an American short story writer and novelist based in Nyack, New York. His stories have appeared in many publications,
including "Esquire", "The New Yorker", and "Harper's". They are frequently set in the Midwest or the Rust Belt, or along the Hudson River in New York.
</item 77>

<item 78>
Paul Vigouroux
Paul Vigouroux (1919–1980), also known as Mathieu Laurier, was a French political activist and anti-communist. He was a member of the Jeunesses Patriotes, La
Cagoule, and was secretary general of the Parti français national-collectiviste (PFNC), a political party that was one of the forerunners of the Legion of
French Volunteers Against Bolshevism.
</item 78>

<item 79>
Estonia
As a member of the European Union, Estonia is considered a high-income economy by the World Bank. The GDP (PPP) per capita of the country, a good indicator of
wealth, was in 2015 $28,781 according to the IMF, between that of Slovak Republic and Lithuania, but below that of other long-time EU members such as Italy or
Spain. The country is ranked 8th in the 2015 Index of Economic Freedom, and the 4th freest economy in Europe. Because of its rapid growth, Estonia has often
been described as a Baltic Tiger beside Lithuania and Latvia. Beginning 1 January 2011, Estonia adopted the euro and became the 17th eurozone member state.
</item 79>

<item 80>
International Women's Day
After the Socialist Party of America organised a Women's Day on February 28, 1909 in New York, the 1910 International Socialist Woman's Conference suggested a
Women's Day be held annually. After women gained suffrage in Soviet Russia in 1917, March 8 became a national holiday there. The day was then predominantly
celebrated by the socialist movement and communist countries until it was adopted in 1975 by the United Nations.
</item 80>

<item 81>
The World's Billionaires
No. Name Net worth (USD) Age Nationality Source (s) of wealth 7000100000000000000 ♠ 1 Gates, Bill Bill Gates $86.0 billion 61 United States Microsoft
7000200000000000000 ♠ 2 Buffett, Warren Warren Buffett $75.6 billion 86 United States Berkshire Hathaway 7000300000000000000 ♠ 3 Bezos, Jeff Jeff Bezos $72.8
billion 53 United States Amazon.com 7000400000000000000 ♠ 4 Ortega, Amancio Amancio Ortega $71.3 billion 80 Spain Inditex, Zara 7000500000000000000 ♠ 5
Zuckerberg, Mark Mark Zuckerberg $56.0 billion 32 United States Facebook 7000600000000000000 ♠ 6 Slim, Carlos Carlos Slim $54.5 billion 77 Mexico América Móvil,
Grupo Carso 7000700000000000000 ♠ 7 Ellison, Larry Larry Ellison $52.2 billion 72 United States Oracle Corporation 7000800000000000000 ♠ 8 Koch,
</item 81>

<item 82>
Eleanor Greatorex
Eleanor Greatorex was born in 1854 in New York City. Her mother was Eliza Pratt Greatorex and her sister, Kathleen Greatorex.
</item 82>

<item 83>
A Jury of Her Peers
"A Jury of Her Peers", written in 1917, is a short story by Susan Glaspell, loosely based on the 1900 murder of John Hossack (not the famed abolitionist), which
Glaspell covered while working as a journalist for the Des Moines Daily News. It is seen as an example of early feminist literature because two female
characters are able to solve a mystery that the male characters cannot. They are aided by their knowledge of women's psychology.
</item 83>

<item 84>
Manon Gropius
Alma Manon Gropius (October 5, 1916 – April 22, 1935) was the daughter of the architect Walter Gropius and the composer and diarist Alma Mahler and the
stepdaughter of the novelist and poet Franz Werfel. She is a "Randfigur" (peripheral person) whose importance lies in her key relationships to major figures: a
muse who inspired the composer Alban Berg as well as Werfel and the Nobel Prize-winning writer Elias Canetti. Manon Gropius is most often cited as the "angel"
and dedicatee of Berg's Violin Concerto (1935).
</item 84>

<item 85>
Francisco H. Vázquez
Francisco H. Vázquez (born June 11, 1949 in Guadalajara, Jalisco, Mexico) is a Mexican-American scholar and public intellectual. Vázquez is currently a tenured
professor of the history of ideas and director of the Hutchins Institute for Public Policy Studies and Community Action at the nationally known Hutchins School
of Liberal Studies at Sonoma State University. He is also the director of the Hutchins Institute for Public Policy Studies and Community Action. He co-authored
the prominent book "Latino/a Thought: Culture, Politics, and Society", (Rowman & Littlefield) with University of California Irvine professor Rodolfo D. Torres
in 2003. A second edition by Vázquez alone was issued on December 2008.
</item 85>

<item 86>
Fleur Adcock
Fleur Adcock; the oldest of two sisters; was born in Papakura by Cyril John Adcock and Irene Robinson Adcock. She spent eight (8) years in England. Marilyn
Duckworth; her sibling is the novelist. Fleur Adcock studied Classics at Victoria University of Wellington, graduating with an MA. She worked as an assistant
lecturer and later an assistant librarian at the University of Otago in Dunedin until 1962. She was married to two famous New Zealand literary personalities. In
August 1952, she married Alistair Campbell (divorced 1958). Then in February 1962 she married Barry Crump, divorcing in 1963.
</item 86>

<item 87>
Economy of the United States
The nation's economy is fueled by abundant natural resources, a well - developed infrastructure, and high productivity. It has the second - highest total -
estimated value of natural resources, valued at $45 trillion in 2016. Americans have the highest average household and employee income among OECD nations, and
in 2010, they had the fourth - highest median household income, down from second - highest in 2007. The United States has held the world's largest national
economy (not including colonial empires) since at least the 1890s. It is the world's third - largest producer of oil and natural gas. In 2016, it was the
world's largest trading nation as well as its second - largest manufacturer, representing a fifth of the global manufacturing output. The U.S. also has both the
largest economy and the largest industrial sector, at 2005 prices according to the UNCTAD. The U.S. not only has the largest internal market for goods, but also
dominates the trade in services. U.S. total trade amounted to $4.92 trillion in 2016. Of the world's 500 largest companies, 134 are headquartered in the US.
</item 87>

<item 88>
The Woman in the Advocate's Gown
The Woman in the Advocate's Gown (German: Die Frau im Talar) is a 1929 Norwegian-German silent drama film directed by Adolf Trotz and starring Aud Egede-Nissen,
Paul Richter and Fritz Kortner. A female lawyer commits suicide after discovering the forgery case she is prosecuting had been committed by her own father.
</item 88>

<item 89>
Deborah Estrin
Estrin has received numerous academic and popular recognitions for her research. She was named one of "Popular Science"'s "Brilliant 10" in 2003. In 2007, she
was elected a Fellow of the American Academy of Arts and Sciences, and in 2009 was inducted into the National Academy of Engineering. She is a fellow of the ACM
and the IEEE.
</item 89>

<item 90>
Philadelphia
According to the Census Bureau, the median household income in 2013 was $36,836, down 7.9 percent from 2008 when the median household income was $40,008 (in
2013 dollars). For comparison, the median household income among metropolitan areas was $60,482, down 8.2 percent in the same period, and the national median
household income was $55,250, down 7.0 percent from 2008. The city's wealth disparity is evident when neighborhoods are compared. Residents in Society Hill had
a median household income of $93,720 while residents in one of North Philadelphia's districts reported the lowest median household income, $14,185.
</item 90>

<item 91>
Income in the United Kingdom
According to the OECD the average household net - adjusted disposable income per capita is $27,029 a year (in USD, ranked 14 / 36 OECD countries), the average
household net financial wealth per capita is estimated at $60,778 (in USD, ranked 8 / 36), and the average net - adjusted disposable income of the top 20% of
the population is an estimated $57,010 a year, whereas the bottom 20% live on an estimated $10,195 a year giving a ratio of 5.6 (in USD, ranked 25 / 36).
</item 91>

<item 92>
Oldest people
Rank Name Sex Birth date Death date Age Place of death or residence Jeanne Calment 21 February 1875 4 August 1997 122 years, 164 days France Sarah Knauss 24
September 1880 30 December 1999 119 years, 97 days United States Lucy Hannah 16 July 1875 21 March 1993 117 years, 248 days United States Marie - Louise
Meilleur 29 August 1880 16 April 1998 117 years, 230 days Canada 5 Violet Brown 10 March 1900 15 September 2017 117 years, 189 days Jamaica 6 Emma Morano 29
November 1899 15 April 2017 117 years, 137 days Italy 7 Nabi Tajima 4 August 1900 Living 7004428270000000000 ♠ 117 years, 93 days Japan 8 Misao Okawa 5 March
1898 1 April 2015 117 years, 27 days Japan 9 María Capovilla 14 September 1889 27 August 2006 116 years,
</item 92>

<item 93>
Suicide
Globally as of 2012, death by suicide occurs about 1.8 times more often in males than females. In the Western world, males die three to four times more often by
means of suicide than do females. This difference is even more pronounced in those over the age of 65, with tenfold more males than females dying by suicide.
Suicide attempts and self-harm are between two and four times more frequent among females. Researchers have attributed the difference between attempted and
completed suicides among the sexes to males using more lethal means to end their lives. However, separating intentional suicide attempts from non-suicidal
self-harm is not currently done in the United States when gathering statistics at the national level.China has one of the highest female suicide rates in the
world and is the only country where it is higher than that of men (ratio of 0.9). In the Eastern Mediterranean, suicide rates are nearly equivalent between
males and females.
</item 93>

<item 94>
Karl Schiller
Karl August Fritz Schiller (24 April 1911 – 26 December 1994) was a German economist and politician of the Social Democratic Party (SPD). From 1966 to 1972, he
was Federal Minister of Economic Affairs and from 1971 to 1972 Federal Minister of Finance. He was the inventor of the "magic square", depicting Economic
equilibrium, and of the "Concerted activity" ("") to reflate the German market. He is thus seen as one of the most influential German economists beside Ludwig
Erhard.
</item 94>

<item 95>
Mohammad Zubair Khan
Dr. Mohammad Zubair Khan has a doctorate in political economy from Johns Hopkins University. After working briefly for the World Bank, he worked at the
International Monetary Fund from 1981 to 1992, assigned to a wide range of countries, including industrial countries in northern Europe and Turkey, developing
countries in south Asia, the oil producing countries in the Middle East and countries in the South Pacific region.
</item 95>

<item 96>
Household income in the United States
Another common measurement of personal income is the mean household income. Unlike the median household income, which divides all households in two halves, the
mean income is the average income earned by American households. In the case of mean income, the income of all households is divided by the number of all
households. The mean income is usually more affected by the relatively unequal distribution of income which tilts towards the top. As a result, the mean tends
to be higher than the median income, with the top earning households boosting it. Overall, the mean household income in the United States, according to the US
Census Bureau 2014 Annual Social and Economic Supplement, was $72,641.
</item 96>

<item 97>
Emmi Pikler
Pikler's third teacher was her own husband, a mathematician and educator through whose experiences she was confirmed in its development physiological
considerations. They decided together, at the birth of her first child, to allow the child freedom of movement and to await her development patiently. At first
they lived in Trieste and later in Budapest. In 1935 Pikler qualified as a pediatrician in Hungary. Their goal was to promote the healthy development of the
child. From the experience with her daughter, she knew that a child must not be stimulated to movement and to games and that every detail in dealing with the
child and their environment is important. Pikler wrote and gave lectures about the care and upbringing of infants and young children. She published her first
book for parents in 1940 and it went through several editions in Hungary and other countries. The ten years that she worked as a family doctor were difficult
for them not only because the family was Jewish, but also because her husband was in prison for political reasons from 1936 to 1945. With the help of the
parents of the children she cared for, she and her family survived the persecution of Jews during World War II.
</item 97>

<item 98>
Mother Country: Britain, the Welfare State, and Nuclear Pollution
Mother Country: Britain, the Welfare State, and Nuclear Pollution (1989) is a work of nonfiction by Marilynne Robinson that tells the story of Sellafield, a
government nuclear reprocessing plant located on the coast of the Irish Sea. The book shows how the closest village to Sellafield suffers from death and disease
due to decades of waste and radiation from the plant. "Mother Country" was a National Book Award finalist for Nonfiction in 1989. While on sabbatical in
England, Robinson's interest in the environmental ramifications of the plant began when she discovered a newspaper article detailing its hazards.
</item 98>

<item 99>
Samuel Estreicher
Samuel Estreicher (born 1948) is Dwight D. Opperman Professor of Law at New York University School of Law, director of its Center for Labor and Employment and
co-director of its Institute of Judicial Administration. He has published scores of articles and several books on labor law, employment law, employment
discrimination law, U.S. foreign relations law, international law, and Supreme Court decisionmaking.
</item 99>

<item 100>
Switzerland
Switzerland has a stable, prosperous and high-tech economy and enjoys great wealth, being ranked as the wealthiest country in the world per capita in multiple
rankings. In 2011 it was ranked as the wealthiest country in the world in per capita terms (with "wealth" being defined to include both financial and
non-financial assets), while the 2013 Credit Suisse Global Wealth Report showed that Switzerland was the country with the highest average wealth per adult in
2013. It has the world's nineteenth largest economy by nominal GDP and the thirty-sixth largest by purchasing power parity. It is the twentieth largest
exporter, despite its small size. Switzerland has the highest European rating in the Index of Economic Freedom 2010, while also providing large coverage through
public services. The nominal per capita GDP is higher than those of the larger Western and Central European economies and Japan. If adjusted for purchasing
power parity, Switzerland ranks 8th in the world in terms of GDP per capita, according to the World Bank and IMF (ranked 15th according to the CIA
Worldfactbook).
</item 100>
=== END ITEM id=0d6e5bca12298d3a ===
