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

=== ITEM id=f25472c04c94f8b3 ===
Gold sentences and facts:
Sentence 0: Jessie Woodrow Wilson Sayre (August 28, 1887 – January 15, 1933) was a daughter of US President Woodrow Wilson and Ellen Louise Axson. She was a political activist, and "She worked vigorously for women's suffrage, social issues, and to promote her father's call for a League of Nations, and emerged as a force in the Massachusetts Democratic Party."
  Fact 0.0: Jessie Woodrow Wilson Sayre was born on August 28, 1887
  Fact 0.1: Jessie Woodrow Wilson Sayre died on January 15, 1933
  Fact 0.2: Jessie Woodrow Wilson Sayre was a daughter of US President Woodrow Wilson and Ellen Louise Axson
  Fact 0.3: Jessie Woodrow Wilson Sayre was a political activist
  Fact 0.4: Jessie Woodrow Wilson Sayre worked vigorously for women's suffrage and social issues
  Fact 0.5: Jessie Woodrow Wilson Sayre worked to promote her father's call for a League of Nations
  Fact 0.6: Jessie Woodrow Wilson Sayre emerged as a force in the Massachusetts Democratic Party
Sentence 1: On October 28, 1919, Congress passed the Volstead Act, the popular name for the National Prohibition Act, over President Woodrow Wilson's veto. The act established the legal definition of intoxicating liquors as well as penalties for producing them. Although the Volstead Act prohibited the sale of alcohol, the federal government lacked resources to enforce it.
  Fact 1.0: On October 28, 1919, Congress passed the Volstead Act
  Fact 1.1: The Volstead Act is the popular name for the National Prohibition Act
  Fact 1.2: Congress passed the Volstead Act over President Woodrow Wilson's veto
  Fact 1.3: The Volstead Act established the legal definition of intoxicating liquors
  Fact 1.4: The Volstead Act established penalties for producing intoxicating liquors
  Fact 1.5: The Volstead Act prohibited the sale of alcohol
  Fact 1.6: The federal government lacked resources to enforce the Volstead Act's prohibition of alcohol sales

Retrieved items:
<item 1>
List of heads of state of South Africa
-- National Party Vorster -- Marais Viljoen (1915 -- 2007) 21 August 1978 10 October 1978 -- National Party Vorster Botha B.J. Vorster (1915 -- 1983) 10 October
1978 4 June 1979 (resigned.) -- National Party Botha 5 Marais Viljoen (1915 -- 2007) 4 June 1979 19 June 1979 -- National Party Botha 19 June 1979 3 September
1984
</item 1>

<item 2>
Alcohol laws of New York
In response to the National Minimum Drinking Age Act in 1984, which reduced by up to 10% the federal highway funding of any state which did not have a minimum
purchasing age of 21, the New York Legislature raised the drinking age from 19 to 21, effective December 1, 1985. (The drinking age had been 18 for many years
before the first raise in 1982, to 19.) Persons under 21 are prohibited from purchasing alcohol or possessing alcohol with the intent to consume, unless the
alcohol was given to that person by their parent or legal guardian. There is no law prohibiting where people under 21 may possess or consume alcohol that was
given to them by their parents. Persons under 21 are prohibited from having a blood alcohol level of 0.02% or higher while driving.
</item 2>

<item 3>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 3>

<item 4>
Alcohol law
Alcohol laws are laws in relation to the manufacture, use, influence and sale of alcohol (also known formally as ethanol) or alcoholic beverages that contains
ethanol. The United States defines an alcoholic beverage as, ``any beverage in liquid form which contains not less than one - half of one percent of alcohol by
volume '', but this definition varies internationally. These laws can restrict those who can produce alcohol, those who can buy it, where one can buy it, or
even prohibit the use and sale of alcohol entirel
</item 4>

<item 5>
John Kerry
Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993. The committee's report, which Kerry endorsed, stated there was "no compelling
evidence that proves that any American remains alive in captivity in Southeast Asia." In 1994 the Senate passed a resolution, sponsored by Kerry and fellow
Vietnam veteran John McCain, that called for an end to the existing trade embargo against Vietnam; it was intended to pave the way for normalization. In 1995,
President Bill Clinton normalized diplomatic relations with the country of Vietnam.
</item 5>

<item 6>
Eighteenth Amendment to the United States Constitution
The Eighteenth Amendment (Amendment XVIII) of the United States Constitution effectively established the prohibition of alcoholic beverages in the United States
by declaring the production, transport, and sale of alcohol (though not the consumption or private possession) illegal. The separate Volstead Act set down
methods for enforcing the Eighteenth Amendment, and defined which ``intoxicating liquors ''were prohibited, and which were excluded from prohibition (e.g., for
medical and religious purposes). The Amendment was the first to set a time delay before it would take effect following ratification, and the first to set a time
limit for its ratification by the states. The requisite number of states had ratified it by January 16, 1919, with the amendment taking effect on January 16,
1920.
</item 6>

<item 7>
Separation of powers under the United States Constitution
Executive power is vested, with exceptions and qualifications, in the President. By law (Section 2.) the president becomes the Commander in Chief of the Army
and Navy, Militia of several states when called into service, has power to make treaties and appointments to office "with the Advice and Consent of the Senate,"
receive Ambassadors and Public Ministers, and "take care that the laws be faithfully executed" (Section 3.) By using these words, the Constitution does not
require the president to personally enforce the law; rather, officers subordinate to the president may perform such duties. The Constitution empowers the
president to ensure the faithful execution of the laws made by Congress and approved by the President. Congress may itself terminate such appointments, by
impeachment, and restrict the president. Bodies such as the War Claims Commission, the Interstate Commerce Commission and the Federal Trade Commission—all
quasi-judicial—often have direct Congressional oversight.
</item 7>

<item 8>
State of the Union
The address fulfills rules in Article II, Section 3 of the U.S. Constitution, requiring the President to periodically ``give to the Congress Information of the
State of the Union, and recommend to their Consideration such measures as he shall judge necessary and expedient. ''During most of the country's first century,
the President primarily only submitted a written report to Congress. After 1913, Woodrow Wilson, the 28th U.S. President, began the regular practice of
delivering the address to Congress in person as a way to rally support for his agenda. With the advent of radio and television, the address is now broadcast
live across the country on many networks.
</item 8>

<item 9>
Prohibition in the United States
Prohibition in the United States was a nationwide constitutional ban on the production, importation, transportation, and sale of alcoholic beverages from 1920
to 1933.
</item 9>

<item 10>
Alcohol laws of Kansas
In response to the National Minimum Drinking Age Act in 1984, which reduced by 10% the federal highway funding of any state which did not have a minimum
drinking age of 21, the Kansas Legislature raised the drinking age from 18 to 21, effective January 1, 1985. Previously, the drinking age for CMB was 18.
Persons under 21 are prohibited from purchasing or possessing any type of alcohol, from consuming alcohol for anything other than religious or prescribed
medicinal purposes, or from having a blood alcohol level of more than. 02%. There is exception for parents wishing to provide their own child CMB under K.S.A.
41 - 727 (e).
</item 10>

<item 11>
Prohibition in the United States
On October 28, 1919, Congress passed the Volstead Act, the popular name for the National Prohibition Act, over President Woodrow Wilson's veto. The act
established the legal definition of intoxicating liquors as well as penalties for producing them. Although the Volstead Act prohibited the sale of alcohol, the
federal government lacked resources to enforce it.
</item 11>

<item 12>
Robert P. Letcher
Robert Perkins Letcher (February 10, 1788 – January 24, 1861) was a politician and lawyer from the US state of Kentucky. He served as a U.S. Representative,
Minister to Mexico, and the 15th Governor of Kentucky. He also served in the Kentucky General Assembly where he was Speaker of the House in 1837 and 1838. A
strong supporter of the Whig Party, he was a friend of Henry Clay and John J. Crittenden.
</item 12>

<item 13>
Dwight D. Eisenhower
That evening, Eisenhower's body was placed onto a train en route to Abilene, Kansas, the last time a funeral train has been used as part of funeral proceedings
of an American president. His body arrived on April 2, and was interred later that day in a small chapel on the grounds of the Eisenhower Presidential Library.
The president's body was buried as a General of the Army. The family used an $80 standard soldier's casket, and dressed Eisenhower's body in his famous short
green jacket. His only medals worn were: the Army Distinguished Service Medal with three oak leaf clusters, the Navy Distinguished Service Medal, and the Legion
of Merit. Eisenhower is buried alongside his son Doud, who died at age 3 in 1921. His wife Mamie was buried next to him after her death in 1979.
</item 13>

<item 14>
Don Draper
Don Draper Mad Men character Jon Hamm as Don Draper First appearance ``Smoke Gets in Your Eyes ''(1.01) Last appearance`` Person to Person'' (7.14) Created by
Matthew Weiner Portrayed by Jon Hamm Brandon Killham (Young Dick Whitman) Information Full name Donald Francis Draper Nickname (s) Don, Dick Aliases Richard
Whitman (birth name) Occupation Senior Partner and Creative Director, Sterling Cooper & Partners (season 6 -- present; End of Season 7 Part 1 for Creative
Director) Founding Partner, Sterling Cooper Draper Pryce (seasons 4 -- 6) Creative Director, Sterling Cooper (seasons 1 -- 3) Family Archibald Whitman
Evangeline Abigail Whitman (stepmother) Uncle Mac (stepfather) Spouse (s) Megan Calvet (1965 -- 1970) Betty Hofstadt (1953 -- 1964) Anna M. Draper (widow of
real Don Draper, div. 1953) Children Sally Beth Draper (daughter) Robert ``Bobby ''Draper (son) Eugene Scott Draper (son) Relatives Adam Whitman (half brother)
</item 14>

<item 15>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 15>

<item 16>
Legal drinking age
The minimum age to purchase and consume varies, but the most common age is 18 years. However, in North America the age limits varies between 18 and 21 years of
age. Throughout the United States the minimum legal age to purchase any alcoholic beverage from a shop, supermarket, liquor store, bar, club or any other
licensed premises is 21 years of age. In Canada each province can decide which minimum age limit is to be set to buy or consume alcohol. Most provinces have a
minimum age of 19 years, while Alberta, Manitoba and Quebec have set a minimum age of 18 years. In South America all countries have set a minimum purchase age
of 18 years, except for Guyana where minors aged 16 or 17 may consume a glass of beer, wine or cider in a restaurant provided they buy a meal, and Paraguay the
only country with a minimum legal purchase and drinking age of 20 years.
</item 16>

<item 17>
Thomas Clarke Rye
Thomas Clarke Rye (June 2, 1863September 12, 1953) was an American politician who served as Governor of Tennessee from 1915 to 1919. An ardent supporter of
prohibition of alcoholic beverages, he helped reunify the state's Democratic Party, which had been divided over the
</item 17>

<item 18>
Matilde Zimmermann
Matilde Zimmermann (born September 6, 1943) is an American author and professor who ran as the Socialist Workers Party candidate for United States Vice
President in 1980. The party had three different Presidential candidates that year, Andrew Pulley, Richard H. Congress and Clifton DeBerry depending on the
state. She was at the time a writer for the party newspaper "The Militant". Zimmermann also ran as an alternate vice presidential candidate for Andrea Gonzales
in some states in 1984; Melvin T. Mason was the presidential candidate.
</item 18>

<item 19>
Term limits in the United States
Office Term limits President Limited to being elected to a total of 2 four - year terms. A President by succession who completes more than two years of a former
President's unfinished term may be elected in his or her own right only once, and 2 more four - year terms are permitted if they complete two years or less.
Becoming a President by succession may happen to someone an unlimited number of times, for example, if he or she is Vice President and the President dies,
resigns or is removed from office via impeachment conviction. Vice President Unlimited four - year terms House of Representatives Unlimited two - year terms
Senate Unlimited six - year terms Supreme Court No term limits, appointed to serve ``during good behavior ''(but can be impeached and removed from office for``
high Crimes and Misdemeanors''); in practice a Justice serves until death or stepping down (by retirement or resignation)
</item 19>

<item 20>
Michael Gerald Ford
Michael Gerald Ford (born March 14, 1950) is the oldest of four children of U.S. President Gerald R. Ford and Betty Ford. Prior to his birth, Ford's mother
wanted to name him after his father. However, Ford's father had always disliked being called "Junior" and he refused to "inflict the nickname on any son." The
Fords settled on his name as a compromise.
</item 20>

<item 21>
John Peter Altgeld
John Peter Altgeld (December 30, 1847 – March 12, 1902) was an American politician and the 20th Governor of Illinois, serving from 1893 until 1897. He was the
first Democrat to govern that state since the 1850s. A leading figure of the Progressive movement, Altgeld signed workplace safety and child labor laws,
pardoned three of the men convicted in the Haymarket Affair, and rejected calls in 1894 to break up the Pullman strike by force. In 1896 he was a leader of the
progressive wing of the Democratic Party, opposing President Grover Cleveland and the conservative Bourbon Democrats. He was defeated for reelection in 1896 in
an intensely fought, bitter campaign.
</item 21>

<item 22>
Twelfth Amendment to the United States Constitution
The person having the greatest number of votes as Vice-President, shall be the Vice-President, if such number be a majority of the whole number of Electors
appointed, and if no person have a majority, then from the two highest numbers on the list, the Senate shall choose the Vice-President; a quorum for the purpose
shall consist of two - thirds of the whole number of Senators, and a majority of the whole number shall be necessary to a choice. But no person constitutionally
ineligible to the office of President shall be eligible to that of Vice-President of the United States.
</item 22>

<item 23>
1936 United States presidential election
Roosevelt won in a landslide, carrying 46 of the 48 states and bringing in many additional Democratic members of Congress. After Lyndon B. Johnson's 61.1
percent share of the popular vote in 1964, Roosevelt's 60.8 percent is the second - largest percentage in U.S. history since the nearly unopposed election of
James Monroe in 1820, and his 98.5% of the electoral vote is the highest in two - party competition. Roosevelt won the largest number of electoral votes ever
recorded at that time, so far only surpassed by Ronald Reagan in 1984, when seven more electoral votes were available to contest. Garner won the highest
percentage of the electoral vote of any vice president. Landon became the second official major - party candidate since the current system was established to
win fewer than ten electoral votes by tying William Howard Taft, who won eight votes in his unsuccessful re-election campaign in 1912. No major - party
candidate has won so few electoral votes since this election. The closest anyone has come was Reagan's 1984 opponent Walter Mondale, who won only thirteen
electoral votes.
</item 23>

<item 24>
William McKinley
William McKinley Jr. (January 29, 1843 – September 14, 1901) was the 25th president of the United States, serving from March 4, 1897, until his assassination
six months into his second term. During his presidency, McKinley led the nation to victory in the Spanish–American War, raised protective tariffs to promote
American industry and kept the nation on the gold standard in a rejection of free silver (effectively, expansionary monetary policy).
</item 24>

<item 25>
President's rule
The article was used for the first time in Uttar Pradesh 1954. It was also used in the state of Patiala and East Punjab States Union (PEPSU) and during the
Vimochana Samaram to dismiss the democratically elected Communist state government of Kerala on 31 July 1959. In the 1970s and 1980s, it was common for the
central government to dismiss state governments led by opposition parties. The Indira Gandhi regime and post-emergency Janata Party were noted for this
practice. Indira Gandhi's government between 1966 and 1977 is known to have imposed President's rule 39 times in different states. Similarly, the Janata Party
which came to power after the emergency issued President's rule in 9 states which were ruled by Congress.
</item 25>

<item 26>
Vance C. McCormick
Vance Criswell McCormick (June 19, 1872 – June 16, 1946) was an American politician and prominent businessman from Harrisburg, Pennsylvania. He served as mayor
of Harrisburg from 1902 to 1905 and as United States Democratic National Committee chairman from 1916 to 1919. He was appointed chair of the American delegation
at the Treaty of Versailles in 1919, under President Woodrow Wilson.
</item 26>

<item 27>
Jessie Woodrow Wilson Sayre
Jessie Woodrow Wilson Sayre (August 28, 1887 – January 15, 1933) was a daughter of US President Woodrow Wilson and Ellen Louise Axson. She was a political
activist, and "She worked vigorously for women's suffrage, social issues, and to promote her father's call for a League of Nations, and emerged as a force in
the Massachusetts Democratic Party."
</item 27>

<item 28>
George VI
Albert assumed the regnal name "George VI" to emphasise continuity with his father and restore confidence in the monarchy. The beginning of George VI's reign
was taken up by questions surrounding his predecessor and brother, whose titles, style and position were uncertain. He had been introduced as "His Royal
Highness Prince Edward" for the abdication broadcast, but George VI felt that by abdicating and renouncing the succession Edward had lost the right to bear
royal titles, including "Royal Highness". In settling the issue, George's first act as king was to confer upon his brother the title and style "His Royal
Highness The Duke of Windsor", but the Letters Patent creating the dukedom prevented any wife or children from bearing royal styles. George VI was also forced
to buy from Edward the royal residences of Balmoral Castle and Sandringham House, as these were private properties and did not pass to George VI automatically.
Three days after his accession, on his 41st birthday, he invested his wife, the new queen consort, with the Order of the Garter.
</item 28>

<item 29>
Term of office
In the United States, the president of the United States is elected indirectly through the United States Electoral College to a four - year term, with a term
limit of two terms (totaling eight years) or a maximum of ten years if the president acted as president for two years or less in a term where another was
elected as president, imposed by the Twenty - second Amendment to the United States Constitution, ratified in 1951.
</item 29>

<item 30>
Twenty-fifth Amendment to the United States Constitution
On July 21, 2007, President Bush again invoked Section 3 in response to having to undergo a colonoscopy, temporarily transferring his powers to Vice President
Cheney. President Bush invoked Section 3 at 7: 16 a.m. EDT. He reclaimed his powers at 9: 21 a.m. EDT. As happened in 2002, Bush specifically cited Section 3
when he transferred the Presidential powers to the Vice President and when he reclaimed those powers.
</item 30>

<item 31>
44th United States Congress
The Forty-fourth United States Congress was a meeting of the legislative branch of the United States federal government, consisting of the United States Senate
and the United States House of Representatives. It met in Washington, D.C. from March 4, 1875, to March 4, 1877, during the seventh and eighth years of Ulysses
S. Grant's presidency. The apportionment of seats in the House of Representatives was based on the Ninth Census of the United States in 1870. For the first time
since the American Civil War, the House had a Democratic majority. The Senate maintained a Republican majority.
</item 31>

<item 32>
Ellen Hamlin
Ellen Vesta Emery Hamlin (September 14, 1835 – February 1, 1925) was the second wife of Vice President Hannibal Hamlin who served in the first term of the
administration of President Abraham Lincoln. They were married a year after the death of his first wife Sarah Jane Emery in 1855 who was also her half-sister.
She had two children with Hannibal Hamlin: Hannibal Emery, who later became the attorney general of Maine, and Frank. Hamlin also had four children from his
first marriage: George Hamlin, Charles Hamlin, Cyrus Hamlin, and Sarah Hamlin Batchelder.
</item 32>

<item 33>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 33>

<item 34>
Peregrine White
Peregrine White (c. November 20, 1620 -- July 20, 1704) was the first baby boy born on the Mayflower in the harbor of Massachusetts, the second baby born on the
Mayflower's historic voyage, and the first known English child born to the Pilgrims in America. His parents, William White and his pregnant wife Susanna, with
their son Resolved White and two servants, came on the Pilgrim ship Mayflower in 1620. Peregrine White was born while the Mayflower lay at anchor in the harbor
at Cape Cod. In later life he became a person of note in Plymouth Colony, active in both military and government affairs.
</item 34>

<item 35>
Declaration of war by the United States
The United States has formally declared war against foreign nations five separate times, each upon prior request by the President of the United States. Four of
those five declarations came after hostilities had begun. James Madison reported that in the Federal Convention of 1787, the phrase ``make war ''was changed
to`` declare war'' in order to leave to the Executive the power to repel sudden attacks but not to commence war without the explicit approval of Congress.
Debate continues as to the legal extent of the President's authority in this regard. Public opposition to American involvement in foreign wars, particularly
during the 1930s, was expressed as support for a Constitutional Amendment that would require a national referendum on a declaration of war. Several
Constitutional Amendments, such as the Ludlow Amendment, have been proposed that would require a national referendum on a declaration of war.
</item 35>

<item 36>
Mr. Smith Goes to Washington
The governor of an unnamed western state, Hubert ``Happy ''Hopper (Guy Kibbee), has to pick a replacement for recently deceased U.S. Senator Sam Foley. His
corrupt political boss, Jim Taylor (Edward Arnold), pressures Hopper to choose his handpicked stooge, while popular committees want a reformer, Henry Hill. The
governor's children want him to select Jefferson Smith (James Stewart), the head of the Boy Rangers. Unable to make up his mind between Taylor's stooge and the
reformer, Hopper decides to flip a coin. When it lands on edge -- and next to a newspaper story on one of Smith's accomplishments -- he chooses Smith,
calculating that his wholesome image will please the people while his naïveté will make him easy to manipulate.
</item 36>

<item 37>
Hillary Clinton
Raised in the Chicago suburb of Park Ridge, Clinton graduated from Wellesley College in 1969 and earned a Juris Doctor from Yale Law School in 1973. After
serving as a congressional legal counsel, she moved to Arkansas and married future president Bill Clinton in 1975; the two had met at Yale. In 1977, she
co-founded Arkansas Advocates for Children and Families. She was appointed the first female chair of the Legal Services Corporation in 1978, and became the
first female partner at Little Rock's Rose Law Firm the following year. As First Lady of Arkansas, she led a task force whose recommendations helped reform
Arkansas's public schools.
</item 37>

<item 38>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 38>

<item 39>
Jeffrey Peterson
Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank"
Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017
print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
</item 39>

<item 40>
Modern history
In 1912, the Republic of China was established and Sun Yat-sen was inaugurated in Nanjing as the first Provisional President. But power in Beijing already had
passed to Yuan Shikai, who had effective control of the Beiyang Army, the most powerful military force in China at the time. To prevent civil war and possible
foreign intervention from undermining the infant republic, leaders agreed to Army's demand that China be united under a Beijing government. On March 10, in
Beijing, Shikai was sworn in as the second Provisional President of the Republic of China.
</item 40>

<item 41>
John F. Thorson
The United States Army ship which served in the Pacific Ocean at the end of World War II was named in his honor.
</item 41>

<item 42>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 42>

<item 43>
History of the United States public debt
Debt held by the public was $15.05 billion or 16.5% of GDP in 1930. When Franklin D. Roosevelt took office in 1933, the public debt was almost $20 billion, 20%
of GDP. Decreased tax revenues and spending on social programs during the Great Depression increased the debt and by 1936, the public debt had increased to
$33.7 billion, approximately 40% of GDP. During its first term, the Roosevelt administration ran large annual deficits of between 2 and 5% of GDP. By 1939, the
debt held by the public had increased to $39.65 billion or 43% of GDP. The buildup and involvement in World War II during the presidencies of F.D. Roosevelt and
Harry S. Truman led to the largest increase in public debt. Public debt rose over 100% of GDP to pay for the mobilization before and during the war. Public debt
was $251.43 billion or 112% of GDP at the conclusion of the war in 1945 and was $260 billion in 1950.
</item 43>

<item 44>
Baby boomers
The phrase baby boom refers to a noticeable increase in the birth rate. The post-war population increase was described as a ``boom ''by various newspaper
reporters, including Sylvia F. Porter in a column for the May 4, 1951, edition of the New York Post, based on the increase in the population of the U.S. of
2,357,000 in 1950. According to the Oxford English Dictionary, the first recorded use of`` baby boomer'' is from 1970 in an article in The Washington Post.
Various authors have delimited the baby boom period differently. Landon Jones, in his book Great Expectations: America and the Baby Boom Generation (1980),
defined the span of the baby - boom generation as extending from 1943 through 1960, when annual births increased over 4,000,000. Authors William Strauss and
Neil Howe, well known for their generational theory, define the social generation of Boomers as that cohort born from 1943 to 1960, who were too young to have
any personal memory of World War II, but old enough to remember the postwar American High.
</item 44>

<item 45>
Jeffrey Peterson
In 2005, Peterson was appointed to the cross-border transactions committee of the Arizona Department of Real Estate. The committee is focused on international
real estate transactions between residents of Arizona and Mexico. In the same year, he was appointed as the chairman of the Technology Subcommittee of the 2006
Executive Bond Committee, by Phoenix Mayor Phil Gordon. The $850 million bond initiative was approved by voters in March 2006. He also financially supported the
March 25, 2006, and April 10, 2006, reform marches organized by immigrants and he was a co-host at a June 1, 2006, fundraiser for Arizona Senatorial candidate
Jim Pederson, featuring former president, Bill Clinton. Jeffrey held a fundraiser at his residence for Barack Obama featuring Democratic National Committee
Chairman Howard Dean and actress Scarlett Johansson on August 21, 2008. Peterson was named as a co-host at an October 19, 2016 fundraising event for Democratic
candidate Hillary Clinton featuring Chelsea Clinton at a private residence in Phoenix.In 2013, Peterson was appointed to the Board of Directors of the U.S.
Philippines Society, a Washington, D.C.
</item 45>

<item 46>
United States Marijuana Party
The United States Marijuana Party (officially the U.S. Marijuana Party™) is a cannabis political party in the United States founded in 2002 by Loretta Nall
specifically to end the war on drugs and to legalize cannabis. Their policies also include other socially libertarian positions. The party is active in Vermont,
has local chapters in several other states, and is affiliated with international cannabis political parties.
</item 46>

<item 47>
New York Times Co. v. United States
President Richard Nixon had claimed executive authority to force the Times to suspend publication of classified information in its possession. The question
before the court was whether the constitutional freedom of the press, guaranteed by the First Amendment, was subordinate to a claimed need of the executive
branch of government to maintain the secrecy of information. The Supreme Court ruled that the First Amendment did protect the right of The New York Times to
print the materials.
</item 47>

<item 48>
List of American Dad! characters
Steve ultimately tricks Barry into taking his medication, reverting him back to his usual self. This facet of his personality is hinted at when he helps Snot
and Toshi beat up a drugged Steve and screams that they should kill Steve's whole family. Barry describes his parents as ignorant and implies that they engage
in bondage sex play and smoke pot. Other statements about his parents imply that they abuse him or are negligent, making him sleep in their basement and often
forgetting he is their son (and that they even have a son).
</item 48>

<item 49>
Alson Streeter
Alson Jenness Streeter (January 18, 1823 – November 24, 1901) was an American farmer, miner and politician who was the Union Labor Party nominee in the United
States presidential election of 1888. Streeter, alongside his vice presidential running mate Charles E. Cunningham of Arkansas, finished fourth in a field of
six in the election, garnering 149,115 votes or 1.31 percent of the nationwide total.
</item 49>

<item 50>
David Gardiner Tyler
David Gardiner Tyler (July 12, 1846 – September 5, 1927), was a U.S. Democratic Party politician and the ninth child and fourth son of John Tyler, the tenth
President of the United States.
</item 50>

<item 51>
Eugene V. Debs
Eugene Victor Debs (November 5, 1855 – October 20, 1926) was an American socialist, political activist, trade unionist, one of the founding members of the
Industrial Workers of the World (IWW) and five times the candidate of the Socialist Party of America for President of the United States. Through his
presidential candidacies as well as his work with labor movements, Debs eventually became one of the best-known socialists living in the United States.
</item 51>

<item 52>
President of Mexico
The presidential term was set at four years from 1821 to 1934, and has been set at six years since 1934. The president is elected by direct, popular, universal
suffrage. Whoever wins a simple plurality of the national vote is elected; there is no runoff election.
</item 52>

<item 53>
United States presidential nominating convention
In 1831 the Anti-Masonic Party convened in Baltimore, Maryland to select a single presidential candidate agreeable to the whole party leadership in the 1832
presidential election. The National Republican and Democratic Parties soon followed suit.
</item 53>

<item 54>
John Kerry
On April 22, 1971, Kerry appeared before a U.S. Senate committee hearing on proposals relating to ending the war. The day after this testimony, Kerry
participated in a demonstration with thousands of other veterans in which he and other Vietnam War veterans threw their medals and service ribbons over a fence
erected at the front steps of the United States Capitol building to dramatize their opposition to the war. Jack Smith, a Marine, read a statement explaining why
the veterans were returning their military awards to the government. For more than two hours, almost 1000 angry veterans tossed their medals, ribbons, hats,
jackets, and military papers over the fence. Each veteran gave his or her name, hometown, branch of service and a statement. Kerry threw some of his own
decorations and awards as well as some given to him by other veterans to throw. As Kerry threw his decorations over the fence, his statement was: "I'm not doing
this for any violent reasons, but for peace and justice, and to try and make this country wake up once and for all."
</item 54>

<item 55>
Natural-born-citizen clause
The U.S. Constitution uses but does not define the phrase ``natural born Citizen '', and various opinions have been offered over time regarding its precise
meaning. The consensus of early 21st - century constitutional scholars, together with relevant case law, is that natural - born citizens include, subject to
exceptions, those born in the United States. Many scholars have also concluded that those who meet the legal requirements for U.S. citizenship`` at the moment
of birth'', regardless of place of birth, are also natural - born citizens. Every president to date was either a citizen at the adoption of the Constitution in
1789 or was born in the United States; of these there have been seven that had at least one parent who was not born on U.S. soil.
</item 55>

<item 56>
USS Brownson (DD-868)
USS "Brownson" (DD-868), a "Gearing"-class destroyer, was the second ship of the United States Navy to be named for Rear Admiral Willard H. Brownson, USN
(1845–1935).
</item 56>

<item 57>
1968 United States presidential election
Incumbent Democratic President Lyndon B. Johnson had been the early front - runner for his party's nomination, but he announced his withdrawal from the race
after anti-Vietnam War candidate Eugene McCarthy finished second in the New Hampshire primary. McCarthy, former Attorney General Robert F. Kennedy, and Vice
President Humphrey emerged as the three major candidates in the Democratic primaries until Kennedy was assassinated in June 1968. Humphrey won the presidential
nomination at the 1968 Democratic National Convention, which saw numerous anti-war protests. Nixon entered the 1968 Republican primaries as the front - runner,
and he defeated Nelson Rockefeller, Ronald Reagan, and other candidates at the 1968 Republican National Convention to win his party's nomination. Governor
George Wallace of Alabama ran on the American Independent Party ticket, campaigning in favor of racial segregation.
</item 57>

<item 58>
Act Prohibiting Importation of Slaves
The Act Prohibiting Importation of Slaves of 1807 (2 Stat. 426, enacted March 2, 1807) is a United States federal law that stated that no new slaves were
permitted to be imported into the United States. It took effect in 1808, the earliest date permitted by the United States Constitution.
</item 58>

<item 59>
1824 United States presidential election
The United States presidential election of 1824 was the tenth quadrennial presidential election, held from Tuesday, October 26, to Thursday, December 2, 1824.
John Quincy Adams was elected President on February 9, 1825. The election was the only one in history to be decided by the House of Representatives under the
provisions of the Twelfth Amendment to the United States Constitution after no candidate secured a majority of the electoral vote. It was also the first U.S.
presidential election where the popular vote was recorded, and the only presidential election in which the candidate who received a plurality of electoral votes
(Andrew Jackson) did not become President, a source of great bitterness for Jackson and his supporters, who proclaimed the election of Adams a corrupt bargain.
</item 59>

<item 60>
Ram Nath Kovind
Ram Nath Kovind (born 1 October 1945) is the 14th and current President of India, in office since 25 July 2017. Previously he had served as the Governor of
Bihar from 2015 to 2017 and was a Member of Parliament, Rajya Sabha from 1994 to 2006. Kovind was nominated as a presidential candidate by the ruling NDA
coalition and won the 2017 presidential election, becoming the second Dalit to be elected to the post of President.
</item 60>

<item 61>
Thompson submachine gun
The Thompson submachine gun is an American submachine gun invented by John T. Thompson in 1918 which became infamous during the Prohibition era, being a
signature weapon of various crime syndicates in the United States. It was a common sight in the media of the time, being used by both law enforcement officers
and criminals. The Thompson submachine gun was also known informally as the "Tommy Gun", "Tôm Sông", "Annihilator", "Chicago Typewriter", "Chicago Submachine",
"Chicago Piano", "Chicago Style", "Chicago Organ Grinder", "Trench Broom", "Trench Sweeper", "Drum Gun","The Chopper", and simply "The Thompson".
</item 61>

<item 62>
1920 United States presidential election
Socialist Party candidate Eugene V. Debs received 913,664 popular votes (3.4 percent), despite the fact that he was in prison at the time for advocating
non-compliance with the draft during World War I. This was the largest number of popular votes ever received by a Socialist Party candidate in the United
States, although not the largest percentage of the popular vote. Debs received double this percentage in the election of 1912. The 1920 election was Debs' fifth
and last attempt to become president.
</item 62>

<item 63>
African-American candidates for President of the United States
In 1888 Frederick Douglass was invited to speak at the Republican National Convention. Afterward during the roll call vote, he received one vote, so was
nominally a candidate for the presidency. In those years, the candidates for the presidency and vice presidency were chosen by state representatives voting at
the nominating convention. Many decisions were made by negotiations of state and party leaders ``behind closed doors. ''Douglass was not a serious candidate in
contemporary terms.
</item 63>

<item 64>
1936 United States presidential election
United States presidential election, 1936 ← 1932 November 3, 1936 1940 → 531 electoral votes of the Electoral College 266 electoral votes needed to win Turnout
61.0% 4.1 pp Nominee Franklin D. Roosevelt Alf Landon Party Democratic Republican Home state New York Kansas Running mate John Nance Garner Frank Knox Electoral
vote 523 8 States carried 46 Popular vote 27,747,636 16,679,543 Percentage 60.8% 36.5% Presidential election results map. Blue denotes those won by Roosevelt /
Garner, red denotes states won by Landon / Knox. Numbers indicate the number of electoral votes allotted to each state. President before election Franklin D.
Roosevelt Democratic Elected President Franklin D. Roosevelt Democratic
</item 64>

<item 65>
Era of Good Feelings
The Era of Good Feelings marked a period in the political history of the United States that reflected a sense of national purpose and a desire for unity among
Americans in the aftermath of the War of 1812. The era saw the collapse of the Federalist Party and an end to the bitter partisan disputes between it and the
dominant Democratic - Republican Party during the First Party System. President James Monroe strove to downplay partisan affiliation in making his nominations,
with the ultimate goal of national unity and eliminating parties altogether from national politics. The period is so closely associated with Monroe's presidency
(1817 -- 1825) and his administrative goals that his name and the era are virtually synonymous.
</item 65>

<item 66>
Mitt Romney
Willard Mitt Romney was born on March 12, 1947, at Harper University Hospital in Detroit, Michigan, one of four children born to automobile executive George W.
Romney (1907–1995) and homemaker Lenore Romney (née LaFount; 1908–1998). His mother was a native of Logan, Utah, and his father was born to American parents in
a Mormon colony in Chihuahua, Mexico. Of primarily English descent, he also has Scottish and German ancestry. A fifth-generation member of the LDS Church, he is
a great-grandson of Miles Park Romney and a great-great-grandson of Miles Romney, who converted to the faith in its first decade. Another
great-great-grandfather, Parley P. Pratt, helped lead the early church.
</item 66>

<item 67>
2000 United States presidential election
The United States presidential election of 2000 was the 54th quadrennial presidential election. It was held on Tuesday, November 7, 2000. Republican candidate
George W. Bush, the Governor of Texas and the eldest son of the 41st President George H.W. Bush, narrowly defeated Democratic nominee Al Gore, the incumbent
vice president. It was the fourth of five presidential elections in which the winning candidate lost the popular vote.
</item 67>

<item 68>
List of heads of state of South Africa
No State President (Birth -- Death) Portrait Tenure Elected Political affiliation (at time of appointment) Prime Minister Took office Left office Charles
Robberts Swart (1894 -- 1982) 31 May 1961 1 June 1967 (resigned.) -- National Party Verwoerd Vorster -- Eben Dönges (1898 -- 1968) Elected but did not take
office because of illness National Party -- Jozua François Naudé (1889 -- 1969) 1 June 1967 10 April 1968 -- National Party Vorster Jacobus Johannes Fouché
(1898 -- 1980) 10 April 1968 9 April 1975 -- National Party Vorster -- Johannes de Klerk (1903 -- 1979) 9 April 1975 19 April 1975 -- National Party Vorster
Nico Diederichs (1903 -- 1978) 19 April 1975 21 August 1978 (died in office.)
</item 68>

<item 69>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 69>

<item 70>
Independence Day (United States)
Coincidentally, both John Adams and Thomas Jefferson, the only signers of the Declaration of Independence later to serve as Presidents of the United States,
died on the same day: July 4, 1826, which was the 50th anniversary of the Declaration. Although not a signer of the Declaration of Independence, James Monroe,
another Founding Father who was elected as President, also died on July 4, 1831. He was the third President in a row who died on the anniversary of
independence. Calvin Coolidge, the 30th President, was born on July 4, 1872; so far he is the only U.S. President to have been born on Independence Day.
</item 70>

<item 71>
Vice President of the United States
The vice president is a statutory member of the National Security Council under the National Security Act of 1947, and through the 25th Amendment is the highest
- ranking official in the presidential line of succession in the executive branch of the federal government. The executive power of both the vice president and
the president is granted under Article Two, Section One of the Constitution. The vice president is indirectly elected, together with the president, to a four -
year term of office by the people of the United States through the Electoral College. The Office of the Vice President of the United States assists and
organizes the vice president's official functions.
</item 71>

<item 72>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 72>

<item 73>
New Deal
By 1936, the term ``liberal ''typically was used for supporters of the New Deal and`` conservative'' for its opponents. From 1934 to 1938, Roosevelt was
assisted in his endeavors by a ``pro-spender ''majority in Congress (drawn from two - party, competitive, non-machine, progressive and left party districts). In
the 1938 midterm election, Roosevelt and his liberal supporters lost control of Congress to the bipartisan conservative coalition. Many historians distinguish
between a`` First New Deal'' (1933 -- 1934) and a ``Second New Deal ''(1935 -- 1938), with the second one more liberal and more controversial.
</item 73>

<item 74>
The Dukes of Hazzard
Government to refrain from distilling moonshine in exchange for Bo and Luke's freedom. As a result, Bo and Luke are on probation and not allowed to carry
firearms -- instead, they often use compound bows, sometimes with arrows tipped with dynamite -- or to leave Hazzard County unless they get probation permission
from their probation officer, Boss Hogg, although the exact details of their probation terms vary from episode to episode. Sometimes it is implied that they
would be jailed for merely crossing the county line; on other occasions, it is shown that they may leave Hazzard, as long as they are back within a certain time
limit. Several other technicalities of their probation also came into play at various times.
</item 74>

<item 75>
Child labor laws in the United States
The common legal opinion on federal child labor regulation reversed in the 1930s. Congress passed the Fair Labor Standards Act in 1938 regulating the employment
of those under 16 or 18 years of age, and the Supreme Court upheld the law. After this shift, the amendment has been described as ``moot ''and effectively part
of the Constitution.
</item 75>

<item 76>
One-child policy
On October 29, 2015, it was reported that the existing law would be changed to a two - child policy, citing a statement from the Communist Party of China. The
new law became effective on January 1, 2016, following its passage in the standing committee of the National People's Congress on December 27, 2015.
</item 76>

<item 77>
Jack Fellure
Lowell Jackson Fellure (born October 3, 1931) is an American perennial political candidate and retired engineer. He was the presidential nominee of the
Prohibition Party for the 2012 presidential election.
</item 77>

<item 78>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 78>

<item 79>
Chrétien DuBois
Several prominent Americans figure among Chretien du Bois' descendants, including former governor of Massachusetts William Floyd Weld, actor Marlon Brando, Jr.,
painter Mary Cassatt, journalist Maria Shriver (wife of California governor Arnold Schwarzenegger), Samuel Walton, General George Smith Patton III and film
director George Lucas. W. E. B. Du Bois is also said to be a descendant.
</item 79>

<item 80>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 80>

<item 81>
Iran
On November 4, 1979, a group of students seized the United States Embassy and took the embassy with 52 personnel and citizens hostage, after the United States
refused to return Mohammad Reza Pahlavi to Iran to face trial in the court of the new regime. Attempts by the Jimmy Carter administration to negotiate for the
release of the hostages, and a failed rescue attempt, helped force Carter out of office and brought Ronald Reagan to power. On Jimmy Carter's final day in
office, the last hostages were finally set free as a result of the Algiers Accords.
</item 81>

<item 82>
President of the Continental Congress
Fourteen men served as president of Congress. The first was Peyton Randolph, who was elected on September 5, 1774. The last president, Cyrus Griffin, resigned
in November 1788. President John Hancock is remembered for his large, bold signature on the Declaration of Independence, which was adopted and signed during his
presidency.
</item 82>

<item 83>
Dwight B. Heath
Dwight B. Heath (born November 19, 1930) is Research Professor of Anthropology at Brown University in Providence, Rhode Island. He has published extensively in
many areas of anthropology, especially on the subject of alcohol drinking patterns and their relationship to culture. Heath earned his Ph.D. from Yale in 1959,
as well as his undergraduate degree from Harvard. Heath has critiqued the viability of neo-prohibitionism as an effective approach to reducing alcohol abuse and
consults on a diversity of issues with governments and scientific organizations around the world.
</item 83>

<item 84>
President of the Senate
The Vice President of the United States is assigned the responsibility of presiding over the Senate and designated as its president by the United States
Constitution. The vice president, as President of the Senate, has the authority (ex officio, for he or she is not an elected member of the Senate) to cast a tie
- breaking vote. Other than this, the rules of the Senate grant its president very little power (in contrast to the powerful office of Speaker of the House of
Representatives).
</item 84>

<item 85>
Frank Orren Lowden
Frank Orren Lowden (January 26, 1861 – March 20, 1943) was a Republican Party politician who served as the 25th Governor of Illinois and as a United States
Representative from Illinois. He was also a candidate for the Republican presidential nominations in 1920 and 1928.
</item 85>

<item 86>
Pharmaceutical industry
Prior to the second world war, birth control was prohibited in many countries, and in the United States even the discussion of contraceptive methods sometimes
led to prosecution under Comstock laws. The history of the development of oral contraceptives is thus closely tied to the birth control movement and the efforts
of activists Margaret Sanger, Mary Dennett, and Emma Goldman. Based on fundamental research performed by Gregory Pincus and synthetic methods for progesterone
developed by Carl Djerassi at Syntex and by Frank Colton at G.D. Searle & Co., the first oral contraceptive, Enovid, was developed by E.D. Searle and Co. and
approved by the FDA in 1960. The original formulation incorporated vastly excessive doses of hormones, and caused severe side effects. Nonetheless, by 1962, 1.2
million American women were on the pill, and by 1965 the number had increased to 6.5 million. The availability of a convenient form of temporary contraceptive
led to dramatic changes in social mores including expanding the range of lifestyle options available to women, reducing the reliance of women on men for
contraceptive practice, encouraging the delay of marriage, and increasing pre-marital co-habitation.
</item 86>

<item 87>
Office of National Drug Control Policy
Office of National Drug Control Policy Agency overview Formed October 27, 1986; 30 years ago (1986 - 10 - 27) Headquarters Washington, D.C., U.S. Annual budget
$31.4 billion Agency executive Richard Baum (Acting), Director Parent agency Executive Office of the President Website
usa.gov/federal-agencies/office-of-national-drug-control-policy
</item 87>

<item 88>
Peggy Olson
At the end of Season 1, which takes place just before Thanksgiving 1960, Peggy is promoted to Junior Copywriter, heading up the new Clearasil account. Just
after receiving the promotion, Peggy begins experiencing severe abdominal pain; she attributes it to a ``bad sandwich ''from the office cart and heads to St.
Mary's Hospital in Brooklyn. She is shocked and in denial when informed she's actually in labor. As she gets up to leave, she collapses, and the hospital staff
moves her into a hospital room in labor and delivery. She gives birth to a healthy baby boy, whom she refuses to hold or look at.
</item 88>

<item 89>
Aaron Friedberg
Aaron Louis Friedberg (born April 16, 1956) served from 2003 to 2005 in the office of the Vice President of the United States as deputy assistant for
national-security affairs and director of policy planning.
</item 89>

<item 90>
Dreams from My Father
Dreams from My Father: A Story of Race and Inheritance (1995) is a memoir by Barack Obama, who was elected as U.S. President in 2008. It explores events of his
early years, up until his entry into law school in 1988. Obama published the memoir in July 1995, when he was starting his political campaign for Illinois
Senate. He had been elected as the first African - American president of the Harvard Law Review in 1990. According to The New York Times, Obama modeled Dreams
from My Father on Ralph Ellison's novel Invisible Man.
</item 90>

<item 91>
Dwight D. Eisenhower
As the 1954 congressional elections approached, and it became evident that the Republicans were in danger of losing their thin majority in both houses,
Eisenhower was among those blaming the Old Guard for the losses, and took up the charge to stop suspected efforts by the right wing to take control of the GOP.
Eisenhower then articulated his position as a moderate, progressive Republican: "I have just one purpose ... and that is to build up a strong progressive
Republican Party in this country. If the right wing wants a fight, they are going to get it ... before I end up, either this Republican Party will reflect
progressivism or I won't be with them anymore."
</item 91>

<item 92>
Kennedy Compound
Ted Kennedy also bought President Kennedy's house from his daughter, Caroline Kennedy. This house now belongs to Ted Kennedy Jr.
</item 92>

<item 93>
North American Free Trade Agreement
The earlier Canada -- United States Free Trade Agreement had been controversial and divisive in Canada, and the 1988 Canadian election involved discussion on
the issue. In that election, more Canadians voted for anti-free trade parties (the Liberals and the New Democrats) but the split caused more seats in parliament
to be won by the pro-free trade Progressive Conservatives (PCs). Mulroney and the PCs had a parliamentary majority and were easily able to pass the 1987 Canada
- U.S. FTA and NAFTA bills. However, he was replaced as Conservative leader and prime minister by Kim Campbell. Campbell led the PC party into the 1993 election
where they were decimated by the Liberal Party under Jean Chrétien, who had campaigned on a promise to renegotiate or abrogate NAFTA; however, Chrétien
subsequently negotiated two supplemental agreements with the new U.S. president. In the U.S., Bush, who had worked to ``fast track ''the signing prior to the
end of his term, ran out of time and had to pass the required ratification and signing of the implementation law to incoming president Bill Clinton.
</item 93>

<item 94>
United Nations Population Fund
In January 2009 President Barack Obama restored US funding to UNFPA, saying in a public statement that he would "look forward to working with Congress to
restore US financial support for the UN Population Fund. By resuming funding to UNFPA, the US will be joining 180 other donor nations working collaboratively to
reduce poverty, improve the health of women and children, prevent HIV/AIDS and provide family planning assistance to women in 154 countries."
</item 94>

<item 95>
Dwight D. Eisenhower
Two controversies during the campaign tested him and his staff, but did not affect the campaign. One involved a report that Nixon had improperly received funds
from a secret trust. Nixon spoke out adroitly to avoid potential damage, but the matter permanently alienated the two candidates. The second issue centered on
Eisenhower's relented decision to confront the controversial methods of Joseph McCarthy on his home turf in a Wisconsin appearance. Just two weeks prior to the
election, Eisenhower vowed to go to Korea and end the war there. He promised to maintain a strong commitment against Communism while avoiding the topic of NATO;
finally, he stressed a corruption-free, frugal administration at home.
</item 95>

<item 96>
George Stephanopoulos
George Stephanopoulos Senior Advisor to the President In office June 7, 1993 -- December 10, 1996 President Bill Clinton Preceded by Bruce Lindsey Succeeded by
Sidney Blumenthal White House Director of Communications In office January 20, 1993 -- June 7, 1993 President Bill Clinton Preceded by Margaret Tutwiler
Succeeded by Mark Gearan Personal details George Robert Stephanopoulos (1961 - 02 - 10) February 10, 1961 (age 57) Fall River, Massachusetts, U.S. Political
party Democratic Spouse (s) Alexandra Wentworth (m. 2001) Children Education Columbia University (BA) Balliol College, Oxford (MA) Website Official website
</item 96>

<item 97>
Sidney Peel
Peel was the second son of Arthur Peel, 1st Viscount Peel, Speaker of the House of Commons and the youngest son of Prime Minister Sir Robert Peel, Bt. His
mother was Adelaide, daughter of William Stratford Dugdale. Peel sat as Member of Parliament for Uxbridge bretween 1918 and 1922. He was also a Colonel in the
British Army. In 1936 he was created a Baronet, of Eyeworth in the County of Bedford.
</item 97>

<item 98>
John Kerry
After returning to the United States, Kerry joined the Vietnam Veterans Against the War (VVAW). Then numbering about 20,000, VVAW was considered by some
(including the administration of President Richard Nixon) to be an effective, if controversial, component of the antiwar movement. Kerry participated in the
"Winter Soldier Investigation" conducted by VVAW of U.S. atrocities in Vietnam, and he appears in a film by that name that documents the investigation.
According to Nixon Secretary of Defense Melvin Laird, "I didn't approve of what he did, but I understood the protesters quite well", and he declined two
requests from the Navy to court martial Reserve Lieutenant Kerry over his antiwar activity.
</item 98>

<item 99>
African-American candidates for President of the United States
Major party, African American candidates for President of the United States could not run in primaries until nearly the third quarter of the 20th century, after
the passage of the Civil Rights Act (1964) and Voting Rights Act (1965) opened up political participation to blacks in the South. Also, party changes to give
more weight to candidates' performance in primaries, rather than to party leaders' negotiation in secret, opened up the fields. In 2008, Senator Barack Obama
was elected the 44th president of the United States, the first African American to win the office.
</item 99>

<item 100>
United States Environmental Protection Agency
The United States Environmental Protection Agency (EPA or sometimes U.S. EPA) is an agency of the federal government of the United States which was created for
the purpose of protecting human health and the environment by writing and enforcing regulations based on laws passed by Congress. President Richard Nixon
proposed the establishment of EPA and it began operation on December 2, 1970, after Nixon signed an executive order. The order establishing the EPA was ratified
by committee hearings in the House and Senate. The agency is led by its Administrator, who is appointed by the President and approved by Congress. The current
Administrator is Scott Pruitt. The EPA is not a Cabinet department, but the Administrator is normally given cabinet rank.
</item 100>
=== END ITEM id=f25472c04c94f8b3 ===
