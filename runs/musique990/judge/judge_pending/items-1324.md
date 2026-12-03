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

=== ITEM id=a54bfd5b47291395 ===
Gold sentences and facts:
Sentence 0: Eugene Victor Debs (November 5, 1855 – October 20, 1926) was an American socialist, political activist, trade unionist, one of the founding members of the Industrial Workers of the World (IWW) and five times the candidate of the Socialist Party of America for President of the United States. Through his presidential candidacies as well as his work with labor movements, Debs eventually became one of the best-known socialists living in the United States.
  Fact 0.0: Eugene Victor Debs was born on November 5, 1855.
  Fact 0.1: Eugene Victor Debs died on October 20, 1926.
  Fact 0.2: Eugene Victor Debs was an American socialist.
  Fact 0.3: Eugene Victor Debs was an American political activist.
  Fact 0.4: Eugene Victor Debs was an American trade unionist.
  Fact 0.5: Eugene Victor Debs was one of the founding members of the Industrial Workers of the World (IWW).
  Fact 0.6: Eugene Victor Debs was five times the candidate of the Socialist Party of America for President of the United States.
  Fact 0.7: Through his presidential candidacies and his work with labor movements, Eugene Victor Debs eventually became one of the best-known socialists living in the United States.
Sentence 1: Socialist Party candidate Eugene V. Debs received 913,664 popular votes (3.4 percent), despite the fact that he was in prison at the time for advocating non-compliance with the draft during World War I. This was the largest number of popular votes ever received by a Socialist Party candidate in the United States, although not the largest percentage of the popular vote. Debs received double this percentage in the election of 1912. The 1920 election was Debs' fifth and last attempt to become president.
  Fact 1.0: Socialist Party candidate Eugene V. Debs received 913,664 popular votes.
  Fact 1.1: Eugene V. Debs received 3.4 percent of the popular vote.
  Fact 1.2: Eugene V. Debs was in prison at the time of that election.
  Fact 1.3: Eugene V. Debs was in prison for advocating non-compliance with the draft during World War I.
  Fact 1.4: The 913,664 popular votes were the largest number of popular votes ever received by a Socialist Party candidate in the United States.
  Fact 1.5: The 913,664 popular votes were not the largest percentage of the popular vote received by a Socialist Party candidate.
  Fact 1.6: Debs received double the 3.4 percent in the election of 1912.
  Fact 1.7: The 1920 election was Debs' fifth attempt to become president.
  Fact 1.8: The 1920 election was Debs' last attempt to become president.

Retrieved items:
<item 1>
Arnold Schwarzenegger
Schwarzenegger ran for re-election against Democrat Phil Angelides, the California State Treasurer, in the 2006 elections, held on November 7, 2006. Despite a
poor year nationally for the Republican party, Schwarzenegger won re-election with 56.0% of the vote compared with 38.9% for Angelides, a margin of well over
one million votes. In recent years, many commentators have seen Schwarzenegger as moving away from the right and towards the center of the political spectrum.
After hearing a speech by Schwarzenegger at the 2006 Martin Luther King, Jr. breakfast, San Francisco mayor Gavin Newsom said that, "[H]e's becoming a Democrat
[… H]e's running back, not even to the center. I would say center-left".
</item 1>

<item 2>
Alson Streeter
Alson Jenness Streeter (January 18, 1823 – November 24, 1901) was an American farmer, miner and politician who was the Union Labor Party nominee in the United
States presidential election of 1888. Streeter, alongside his vice presidential running mate Charles E. Cunningham of Arkansas, finished fourth in a field of
six in the election, garnering 149,115 votes or 1.31 percent of the nationwide total.
</item 2>

<item 3>
Vance C. McCormick
Vance Criswell McCormick (June 19, 1872 – June 16, 1946) was an American politician and prominent businessman from Harrisburg, Pennsylvania. He served as mayor
of Harrisburg from 1902 to 1905 and as United States Democratic National Committee chairman from 1916 to 1919. He was appointed chair of the American delegation
at the Treaty of Versailles in 1919, under President Woodrow Wilson.
</item 3>

<item 4>
President-elect of the United States
No constitutional provision or federal law requires electors to vote according to the results of their state's popular vote, though some states bind their
electors to their pledges by state law. Historically, there have been only a few instances of ``faithless electors ''casting their ballots for a candidate to
whom they were not pledged, and such instances have never resulted in changing the final outcome of a presidential election. The popular vote does not declare
the presidency but the Electoral College vote does. Even if the popular vote goes to one candidate, another may win the electoral vote and the presidency, as
has happened in 1876, 1888, 2000 and 2016.
</item 4>

<item 5>
Political party
At the same time, the political party reached its modern form, with a membership disciplined through the use of a party whip and the implementation of efficient
structures of control. The Home Rule League Party, campaigning for Home Rule for Ireland in the British Parliament was fundamentally changed by the great Irish
political leader Charles Stewart Parnell in the 1880s. In 1882, he changed his party's name to the Irish Parliamentary Party and created a well-organized grass
roots structure, introducing membership to replace "ad hoc" informal groupings. He created a new selection procedure to ensure the professional selection of
party candidates committed to taking their seats, and in 1884 he imposed a firm 'party pledge' which obliged MPs to vote as a bloc in parliament on all
occasions. The creation of a strict party whip and a formal party structure was unique at the time. His party's efficient structure and control contrasted with
the loose rules and flexible informality found in the main British parties; – they soon came to model themselves on the Parnellite model.
</item 5>

<item 6>
African-American candidates for President of the United States
In 1888 Frederick Douglass was invited to speak at the Republican National Convention. Afterward during the roll call vote, he received one vote, so was
nominally a candidate for the presidency. In those years, the candidates for the presidency and vice presidency were chosen by state representatives voting at
the nominating convention. Many decisions were made by negotiations of state and party leaders ``behind closed doors. ''Douglass was not a serious candidate in
contemporary terms.
</item 6>

<item 7>
1824 United States presidential election
The United States presidential election of 1824 was the tenth quadrennial presidential election, held from Tuesday, October 26, to Thursday, December 2, 1824.
John Quincy Adams was elected President on February 9, 1825. The election was the only one in history to be decided by the House of Representatives under the
provisions of the Twelfth Amendment to the United States Constitution after no candidate secured a majority of the electoral vote. It was also the first U.S.
presidential election where the popular vote was recorded, and the only presidential election in which the candidate who received a plurality of electoral votes
(Andrew Jackson) did not become President, a source of great bitterness for Jackson and his supporters, who proclaimed the election of Adams a corrupt bargain.
</item 7>

<item 8>
Arnold Schwarzenegger
Schwarzenegger ran for re-election against Democrat Phil Angelides, the California State Treasurer, in the 2006 elections, held on November 7, 2006. Despite a
poor year nationally for the Republican party, Schwarzenegger won re-election with 56.0% of the vote compared with 38.9% for Angelides, a margin of well over 1
million votes. Around this time, many commentators saw Schwarzenegger as moving away from the right and towards the center of the political spectrum. After
hearing a speech by Schwarzenegger at the 2006 Martin Luther King Jr. breakfast, San Francisco mayor Gavin Newsom said that "[H]e's becoming a Democrat [...
H]e's running back, not even to the center. I would say center-left".
</item 8>

<item 9>
Ron Ehrenreich
Ron Ehrenreich (born 1950) is an American credit union officer and teacher. He was the Vice-Presidential candidate for the Socialist Party USA in the 1988
United States presidential election, as the running mate of Willa Kenoyer. The ticket received 3,882 votes, 2,587 of the votes came from New Jersey. He has been
the treasurer of the Syracuse Cooperative Federal Credit Union since its opening in 1982. He later ran as a Green Party candidate for Onondaga County, New York
Comptroller in 1999. Ron is married to Sondra Roth, and has two children, Hanah and Sam.
</item 9>

<item 10>
1920 United States presidential election
Socialist Party candidate Eugene V. Debs received 913,664 popular votes (3.4 percent), despite the fact that he was in prison at the time for advocating
non-compliance with the draft during World War I. This was the largest number of popular votes ever received by a Socialist Party candidate in the United
States, although not the largest percentage of the popular vote. Debs received double this percentage in the election of 1912. The 1920 election was Debs' fifth
and last attempt to become president.
</item 10>

<item 11>
Matilde Zimmermann
Matilde Zimmermann (born September 6, 1943) is an American author and professor who ran as the Socialist Workers Party candidate for United States Vice
President in 1980. The party had three different Presidential candidates that year, Andrew Pulley, Richard H. Congress and Clifton DeBerry depending on the
state. She was at the time a writer for the party newspaper "The Militant". Zimmermann also ran as an alternate vice presidential candidate for Andrea Gonzales
in some states in 1984; Melvin T. Mason was the presidential candidate.
</item 11>

<item 12>
Eugene V. Debs
Eugene Victor Debs (November 5, 1855 – October 20, 1926) was an American socialist, political activist, trade unionist, one of the founding members of the
Industrial Workers of the World (IWW) and five times the candidate of the Socialist Party of America for President of the United States. Through his
presidential candidacies as well as his work with labor movements, Debs eventually became one of the best-known socialists living in the United States.
</item 12>

<item 13>
Jack Fellure
Lowell Jackson Fellure (born October 3, 1931) is an American perennial political candidate and retired engineer. He was the presidential nominee of the
Prohibition Party for the 2012 presidential election.
</item 13>

<item 14>
1936 United States presidential election
United States presidential election, 1936 ← 1932 November 3, 1936 1940 → 531 electoral votes of the Electoral College 266 electoral votes needed to win Turnout
61.0% 4.1 pp Nominee Franklin D. Roosevelt Alf Landon Party Democratic Republican Home state New York Kansas Running mate John Nance Garner Frank Knox Electoral
vote 523 8 States carried 46 Popular vote 27,747,636 16,679,543 Percentage 60.8% 36.5% Presidential election results map. Blue denotes those won by Roosevelt /
Garner, red denotes states won by Landon / Knox. Numbers indicate the number of electoral votes allotted to each state. President before election Franklin D.
Roosevelt Democratic Elected President Franklin D. Roosevelt Democratic
</item 14>

<item 15>
Labour Party (UK)
The Communist Party of Great Britain was refused affiliation to the Labour Party between 1921 and 1923. Meanwhile, the Liberal Party declined rapidly, and the
party also suffered a catastrophic split which allowed the Labour Party to gain much of the Liberals' support. With the Liberals thus in disarray, Labour won
142 seats in 1922, making it the second largest political group in the House of Commons and the official opposition to the Conservative government. After the
election the now-rehabilitated Ramsay MacDonald was voted the first official leader of the Labour Party.
</item 15>

<item 16>
United States presidential nominating convention
In 1831 the Anti-Masonic Party convened in Baltimore, Maryland to select a single presidential candidate agreeable to the whole party leadership in the 1832
presidential election. The National Republican and Democratic Parties soon followed suit.
</item 16>

<item 17>
1968 United States presidential election
Incumbent Democratic President Lyndon B. Johnson had been the early front - runner for his party's nomination, but he announced his withdrawal from the race
after anti-Vietnam War candidate Eugene McCarthy finished second in the New Hampshire primary. McCarthy, former Attorney General Robert F. Kennedy, and Vice
President Humphrey emerged as the three major candidates in the Democratic primaries until Kennedy was assassinated in June 1968. Humphrey won the presidential
nomination at the 1968 Democratic National Convention, which saw numerous anti-war protests. Nixon entered the 1968 Republican primaries as the front - runner,
and he defeated Nelson Rockefeller, Ronald Reagan, and other candidates at the 1968 Republican National Convention to win his party's nomination. Governor
George Wallace of Alabama ran on the American Independent Party ticket, campaigning in favor of racial segregation.
</item 17>

<item 18>
African-American candidates for President of the United States
Major party, African American candidates for President of the United States could not run in primaries until nearly the third quarter of the 20th century, after
the passage of the Civil Rights Act (1964) and Voting Rights Act (1965) opened up political participation to blacks in the South. Also, party changes to give
more weight to candidates' performance in primaries, rather than to party leaders' negotiation in secret, opened up the fields. In 2008, Senator Barack Obama
was elected the 44th president of the United States, the first African American to win the office.
</item 18>

<item 19>
1936 United States presidential election
Roosevelt won in a landslide, carrying 46 of the 48 states and bringing in many additional Democratic members of Congress. After Lyndon B. Johnson's 61.1
percent share of the popular vote in 1964, Roosevelt's 60.8 percent is the second - largest percentage in U.S. history since the nearly unopposed election of
James Monroe in 1820, and his 98.5% of the electoral vote is the highest in two - party competition. Roosevelt won the largest number of electoral votes ever
recorded at that time, so far only surpassed by Ronald Reagan in 1984, when seven more electoral votes were available to contest. Garner won the highest
percentage of the electoral vote of any vice president. Landon became the second official major - party candidate since the current system was established to
win fewer than ten electoral votes by tying William Howard Taft, who won eight votes in his unsuccessful re-election campaign in 1912. No major - party
candidate has won so few electoral votes since this election. The closest anyone has come was Reagan's 1984 opponent Walter Mondale, who won only thirteen
electoral votes.
</item 19>

<item 20>
2004 United States presidential election
In the afternoon Ohio's Secretary of State, Ken Blackwell, announced that it was statistically impossible for the Democrats to make up enough valid votes in the
provisional ballots to win. At the time provisional ballots were reported as numbering 140,000 (and later estimated to be only 135,000). Faced with this
announcement, John Kerry conceded defeat. Had Kerry won Ohio, he would have won the election despite losing the national popular vote by over 3 million votes, a
complete reversal of the 2000 election when Bush won the presidency despite losing the popular vote to Al Gore by over 500,000 votes.
</item 20>
=== END ITEM id=a54bfd5b47291395 ===

=== ITEM id=7f466c9b11876c3b ===
Gold sentences and facts:
Sentence 0: The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass loosely based on the novel of the same name by Robert Ludlum.  The screenplay was written by Tony Gilroy, Scott Z. Burns and George Nolfi and based on a screen story of the novel by Gilroy.  The Bourne Ultimatum is the third in the Jason Bourne film series, being preceded by The Bourne Identity (2002) and The Bourne Supremacy (2004). The fourth film, The Bourne Legacy, was released in August 2012, without the involvement of Damon, and the fifth film (a direct sequel to Ultimatum), Jason Bourne, was released in July 2016.
  Fact 0.0: The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass.
  Fact 0.1: The Bourne Ultimatum is loosely based on the novel of the same name by Robert Ludlum.
  Fact 0.2: The screenplay of The Bourne Ultimatum was written by Tony Gilroy, Scott Z. Burns and George Nolfi.
  Fact 0.3: The screenplay of The Bourne Ultimatum was based on a screen story of the novel by Gilroy.
  Fact 0.4: The Bourne Ultimatum is the third film in the Jason Bourne film series.
  Fact 0.5: The Bourne Ultimatum is preceded by The Bourne Identity (2002).
  Fact 0.6: The Bourne Ultimatum is preceded by The Bourne Supremacy (2004).
  Fact 0.7: The fourth film, The Bourne Legacy, was released in August 2012 without the involvement of Damon.
  Fact 0.8: The fifth film, Jason Bourne, is a direct sequel to Ultimatum.
  Fact 0.9: Jason Bourne was released in July 2016.
Sentence 1: The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum and a sequel to "The Bourne Supremacy" (1986). First published in 1990, it was the last Bourne novel to be written by Ludlum himself. Eric Van Lustbader wrote a sequel titled "The Bourne Legacy" fourteen years later.
  Fact 1.0: The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum.
  Fact 1.1: The Bourne Ultimatum is a sequel to "The Bourne Supremacy" (1986).
  Fact 1.2: The Bourne Ultimatum was first published in 1990.
  Fact 1.3: The Bourne Ultimatum was the last Bourne novel to be written by Ludlum himself.
  Fact 1.4: Eric Van Lustbader wrote a sequel titled "The Bourne Legacy" fourteen years later.

Retrieved items:
<item 1>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the Jason
Bourne novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by The Bourne Identity (2002), The Bourne Supremacy (2004), and
The Bourne Ultimatum (2007). Although this film has the same title as Van Lustbader's first Bourne novel, The Bourne Legacy, the actual screenplay bears little
resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross (played by
Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 1>

<item 2>
The Bourne Betrayal
The Bourne Betrayal is the title for the novel by Eric Van Lustbader and the fifth novel in the Jason Bourne series created by Robert Ludlum. It was published
in June 2007. It is Lustbader's second Bourne novel, following "The Bourne Legacy" that was published in 2004. Lustbader has written a sequel to "The Bourne
Betrayal" titled "The Bourne Sanction".
</item 2>

<item 3>
Bourne (film series)
Producer Frank Marshall said Universal Pictures is hoping to plan a sequel to Jason Bourne, making it the sixth Bourne film. He also stated that a sequel to The
Bourne Legacy featuring Renner's Cross is unlikely although he did not explicitly rule it out. However, in March 2017, Matt Damon cast doubt upon a sequel,
hinting that people ``might be done ''with the character.
</item 3>

<item 4>
The Bourne Ultimatum
The Bourne Ultimatum is the third Jason Bourne novel written by Robert Ludlum and a sequel to "The Bourne Supremacy" (1986). First published in 1990, it was the
last Bourne novel to be written by Ludlum himself. Eric Van Lustbader wrote a sequel titled "The Bourne Legacy" fourteen years later.
</item 4>

<item 5>
The Bourne Deception
The Bourne Deception is the title for the novel by Eric Van Lustbader and the seventh novel in the Jason Bourne series created by Robert Ludlum. It was released
on June 9, 2009. It is Lustbader's fourth Bourne novel, following "The Bourne Sanction," which was published in 2008.
</item 5>

<item 6>
The Bourne Supremacy
The Bourne Supremacy is the second Jason Bourne novel written by Robert Ludlum, first published in 1986. It is the sequel to Ludlum's bestseller "The Bourne
Identity" (1980) and precedes Ludlum's final Bourne novel, "The Bourne Ultimatum" (1990).
</item 6>

<item 7>
The Bourne Ultimatum (film)
The Bourne Ultimatum is a 2007 action spy film directed by Paul Greengrass loosely based on the novel of the same name by Robert Ludlum.  The screenplay was
written by Tony Gilroy, Scott Z. Burns and George Nolfi and based on a screen story of the novel by Gilroy.  The Bourne Ultimatum is the third in the Jason
Bourne film series, being preceded by The Bourne Identity (2002) and The Bourne Supremacy (2004). The fourth film, The Bourne Legacy, was released in August
2012, without the involvement of Damon, and the fifth film (a direct sequel to Ultimatum), Jason Bourne, was released in July 2016.
</item 7>

<item 8>
The Bourne Legacy (film)
The Bourne Legacy is a 2012 American action thriller film directed by Tony Gilroy, and is the fourth installment in the series of films adapted from the "Jason
Bourne" novels originated by Robert Ludlum and continued by Eric Van Lustbader, being preceded by "The Bourne Identity" (2002), "The Bourne Supremacy" (2004),
and "The Bourne Ultimatum" (2007). Although this film has the same title as Van Lustbader's first "Bourne" novel, "The Bourne Legacy", the actual screenplay
bears little resemblance to the novel. Unlike the novel, which features Jason Bourne as the principal character, the film centers on black ops agent Aaron Cross
(played by Jeremy Renner), an original character. In addition to Renner, the film stars Rachel Weisz and Edward Norton.
</item 8>

<item 9>
The Bourne Legacy (film)
The titular character Jason Bourne does not appear in The Bourne Legacy, because actor Matt Damon chose not to return for the fourth film, due to Paul
Greengrass not directing. Bourne is shown in pictures and mentioned by name several times throughout the film. Tony Gilroy, co-screenwriter of the first three
films, sought to continue the story of the film series without changing its key events, and parts of The Bourne Legacy take place at the same time as the
previous film, The Bourne Ultimatum (2007).
</item 9>

<item 10>
Bourne (film series)
Film U.S. release date Director Screenwriter (s) Story by Producer (s) The Bourne Identity June 14, 2002 (2002 - 06 - 14) Doug Liman Tony Gilroy and William
Blake Herron Doug Liman, Patrick Crowley and Richard N. Gladstein The Bourne Supremacy July 23, 2004 (2004 - 07 - 23) Paul Greengrass Tony Gilroy Frank
Marshall, Patrick Crowley and Paul L. Sandberg The Bourne Ultimatum August 3, 2007 (2007 - 08 - 03) Tony Gilroy, Scott Z. Burns and George Nolfi Tony Gilroy The
Bourne Legacy August 10, 2012 (2012 - 08 - 10) Tony Gilroy Tony Gilroy and Dan Gilroy Frank Marshall, Patrick Crowley, Jeffrey M. Weiner and Ben Smith Jason
Bourne July 29, 2016 (2016 - 07 - 29) Paul Greengrass Paul Greengrass and Christopher Rouse Matt Damon, Paul Greengrass, Gregory Goodman, Frank Marshall,
Jeffrey M. Weiner and Ben Smith
</item 10>
=== END ITEM id=7f466c9b11876c3b ===
