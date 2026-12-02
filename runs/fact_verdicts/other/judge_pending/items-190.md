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

=== ITEM id=daeb2db7db3aaa02 ===
Gold sentences and facts:
Sentence 0: In 1910 , in conjunction with advocacy work led by Florence Kelley of the National Consumer League , the Women 's Trade Union League ( WTLU ) of Massachusetts under the leadership of Elizabeth Evans took up the cause of minimum wage legislation in Massachusetts . Over the next two years , a coalition of social reform groups and labor advocates in Boston pushed for minimum wage legislation in the state . In 1912 , Massachusetts passed the first American minimum wage legislation , which established a state commission for recommending non-compulsory minimum wages for women and children . Within eight years , at least thirteen U.S. states and the District of Columbia would pass minimum wage laws , with pressure being placed on state legislatures by the National Consumers League in a coalition with other women 's voluntary associations and organized labor . The United States Supreme Court of the Lochner era consistently invalidated compulsory minimum wage laws . Advocates for these minimum wage laws hoped that they would be upheld under the precedent of Muller v. Oregon , which upheld maximum working hours laws for women on the grounds that women required special protection that men did not . However , the Court did not extend this principle to minimum wage laws , considering the latter as interfering with the ability of employers to freely negotiate wage contracts with employees .
  Fact 0.0: In 1910, the Women's Trade Union League (WTLU) of Massachusetts, under the leadership of Elizabeth Evans, took up the cause of minimum wage legislation in Massachusetts.
  Fact 0.1: The 1910 effort was in conjunction with advocacy work led by Florence Kelley of the National Consumer League.
  Fact 0.2: Over the next two years, a coalition of social reform groups and labor advocates in Boston pushed for minimum wage legislation in the state.
  Fact 0.3: In 1912, Massachusetts passed the first American minimum wage legislation.
  Fact 0.4: The 1912 Massachusetts law established a state commission for recommending non-compulsory minimum wages for women and children.
  Fact 0.5: Within eight years, at least thirteen U.S. states and the District of Columbia would pass minimum wage laws.
  Fact 0.6: Pressure on state legislatures came from the National Consumers League, in a coalition with other women's voluntary associations and organized labor.
  Fact 0.7: The United States Supreme Court of the Lochner era consistently invalidated compulsory minimum wage laws.
  Fact 0.8: Advocates for minimum wage laws hoped they would be upheld under the precedent of Muller v. Oregon.
  Fact 0.9: Muller v. Oregon upheld maximum working hours laws for women on the grounds that women required special protection that men did not.
  Fact 0.10: The Court did not extend the Muller v. Oregon principle to minimum wage laws.
  Fact 0.11: The Court considered minimum wage laws as interfering with the ability of employers to freely negotiate wage contracts with employees.
Sentence 1: In 1933 , the Roosevelt administration made the first attempt at establishing a national minimum wage , when a $0.25 per hour standard was set as part of the National Industrial Recovery Act . However , in the 1935 court case Schechter Poultry Corp. v. United States ( 295 U.S. 495 ) , the US Supreme Court declared the act unconstitutional , and the minimum wage was abolished . In 1938 , the minimum wage was re-established pursuant to the Fair Labor Standards Act , once again at $0.25 per hour ( $4.78 in 2017 dollars ) . In 1941 , the Supreme Court upheld the Fair Labor Standards Act in United States v. Darby Lumber Co. , holding that Congress had the power under the Commerce Clause to regulate employment conditions .
  Fact 1.0: In 1933, the Roosevelt administration made the first attempt at establishing a national minimum wage.
  Fact 1.1: The 1933 minimum wage attempt set a $0.25 per hour standard as part of the National Industrial Recovery Act.
  Fact 1.2: In the 1935 court case Schechter Poultry Corp. v. United States (295 U.S. 495), the US Supreme Court declared the National Industrial Recovery Act unconstitutional.
  Fact 1.3: The national minimum wage was abolished after the Schechter Poultry ruling.
  Fact 1.4: In 1938, the minimum wage was re-established under the Fair Labor Standards Act.
  Fact 1.5: The 1938 minimum wage was $0.25 per hour.
  Fact 1.6: The 1938 rate of $0.25 per hour equals $4.78 in 2017 dollars.
  Fact 1.7: In 1941, the Supreme Court upheld the Fair Labor Standards Act in United States v. Darby Lumber Co.
  Fact 1.8: In United States v. Darby Lumber Co., the Court held that Congress had the power under the Commerce Clause to regulate employment conditions.

Retrieved items:
<item 1>
Minimum wage in the United States
Cities , counties , districts , and territories are not included in the calculation . As of October 2016 , there have been 29 states with a minimum wage higher
than the federal minimum . From 2014 to 2015 , nine states increased their minimum wage levels through automatic adjustments , while increases in 11 other
states occurred through referendum or legislative action . Beginning in January 2017 , Massachusetts and Washington state have the highest minimum wages in the
country , at $11.00 per hour . New York City 's minimum wage will be $15.00 per hour by the end of 2018 . State Min . wage ( $ / h ) Tipped ( $ / h ) Youth /
training ( $ / h ) Automatic indexed adjustment Notes Alabama None No Alaska $9.84 $9.84 Yes Minimum wage increased to $9.84 on January 1 , 2018 .
</item 1>

<item 2>
Minimum wage in the United States
Bureau of Labor Statistics '' . Bls.gov . Retrieved 18 October 2017 . Jump up ^ Tritch , Teresa ( March 7 , 2014 ) . `` F.D.R. Makes the Case for the Minimum
Wage '' . New York Times . Retrieved March 7 , 2014 . Jump up ^ Broda , Rudolf ; United States . Bureau of Labor Statistics ( December 1928 ) . Minimum Wage
Legislation in Various Countries : Bulletin of the United States Bureau of Labor Statistics , No. 467 ( PDF ) . Bulletin of the United States Bureau of Labor
Statistics . G.P.O. p. 8 . Jump up ^ Willis J. , Nordlund ( 1997 ) . The quest for a living wage : the history of the federal minimum wage program . Westport ,
Conn. : Greenwood Press . p. 2 . ISBN 9780313264122 . OCLC 33983425 . Jump up ^ Hammond , Matthew B. ( 1913 ) . `` The Minimum Wage in Great Britain and
Australia '' .
</item 2>

<item 3>
Minimum wage in the United States
Research.stlouisfed.org. 13 October 2017 . Retrieved 18 October 2017 . Jump up ^ `` Minimum Wage - Wage and Hour Division ( WHD ) - U.S. Department of Labor ''
. Dol.gov . Retrieved 18 October 2017 . Jump up ^ For a review article that analyzes the classical , Keynesian , and underconsumptionist approaches to wages ,
see Weintraub , Sidney ( December 1956 ) . `` A Macroeconomic Approach to the Theory of Wages '' . The American Economic Review . 46 ( 5 ) : 835 -- 56 .
Retrieved 2013 - 10 - 06 . Jump up ^ Nicholson , Walter ; Snyder , Christopher ( 2012 ) . Microeconomic Theory : Basic Principles and Extensions ( 11 ed . ) .
Mason , OH : South - Western . pp. 27,154 . ISBN 978 - 111 - 1 - 52553 - 8 . Jump up ^ Hazlitt , Henry ( 1979 ) . Economics in One Lesson . Three Rivers Press .
</item 3>

<item 4>
Sweatshops paid women and young workers poverty wages amid long hours and unsafe conditions. Progressive Era reformers secured state minimum-wage laws,
beginning with Massachusetts in 1912; by 1920, at least 13 states and D.C. had laws, though the Supreme Court repeatedly struck down compulsory standards. A
1933 federal minimum wage was invalidated with the National Industrial Recovery Act. The Fair Labor Standards Act restored a $0.25 hourly minimum in 1938,
upheld by the
</item 4>

<item 5>
Minimum wage in the United States
Retrieved November 20 , 2017 Jump up ^ `` Minimum Wage Tracker '' . Economic Policy Institute . Retrieved 2018 - 01 - 17 . Jump up ^ Legislatures , National
Conference of State . `` State Minimum Wages 2017 Minimum Wage by State '' . www.ncsl.org . Retrieved 2017 - 12 - 20 . Jump up ^ `` Raises from Coast to Coast
in 2018 : Workers in 18 States and 19 Cities and Counties Seeing Minimum Wage Increases on January 1 - National Employment Law Project '' . National Employment
Law Project . Retrieved 2018 - 01 - 17 . Jump up ^ `` Minimum Wage Laws in the States - Wage and Hour Division ( WHD ) - U.S. Department of Labor '' .
www.dol.gov . Retrieved 2018 - 01 - 17 . Jump up ^ `` CPI Inflation Calculator '' . www.bls.gov . Retrieved 2017 - 12 - 14 .
</item 5>

<item 6>
Minimum wage in the United States
The Annals of the American Academy of Political and Social Science . 48 : 27 . Jump up ^ Broda , Rudolf ; United States . Bureau of Labor Statistics ( December
1928 ) . Minimum Wage Legislation in Various Countries : Bulletin of the United States Bureau of Labor Statistics , No. 467 ( PDF ) . Bulletin of the United
States Bureau of Labor Statistics . G.P.O. p. 11 . Jump up ^ Jerold L. , , Waltman ( 2000 ) . The politics of the minimum wage . Urbana : University of Illinois
Press . p. 11 . ISBN 9780252025457 . OCLC 42072067 . Jump up ^ Vivien. , Hart , ( 2001 ) . Bound by Our Constitution : Women , Workers , and the Minimum Wage .
Princeton : Princeton University Press . p. 63 . ISBN 9781400821563 . OCLC 700688619 . Jump up ^ Vivien. , Hart , ( 2001 ) .
</item 6>

<item 7>
Minimum wage in the United States
Minimum wage in the United States - wikipedia Minimum wage in the United States Jump to : navigation , search Minimum wage by U.S. state and territory , as of
January 1 , 2018 . Versus the federal rate : Higher Same Lower No state minimum wage law The minimum wage in the United States is set by US labor law and a
range of state and local laws . Employers generally have to pay workers the highest minimum wage prescribed by federal , state , and local law . Since July 24 ,
2009 , the federal government has mandated a nationwide minimum wage of $7.25 per hour . As of January 2018 , there were 29 states with a minimum wage higher
than the federal minimum . From 2017 to 2018 , eight states increased their minimum wage levels through automatic adjustments , while increases in eleven other
states occurred through referendum or legislative action . Washington has the highest state minimum wage at $11.50 per hour . Using 2017 inflation - adjusted
dollars , the federal minimum wage peaked at $11.53 per hour in 1968 .
</item 7>

<item 8>
Minimum wage in the United States
From January 1981 to April 1990 , the minimum wage was frozen at $3.35 per hour , then a record - setting minimum wage freeze . From September 1 , 1997 through
July 23 , 2007 , the federal minimum wage remained constant at $5.15 per hour , breaking the old record . From the United States Department of Labor .
Employment Standards Administration . Wage and Hour Division , the source page has a clickable US map with current and projected state - by - state minimum wage
rates for each state . Some government entities , such as counties and cities , observe minimum wages that are higher than the state as a whole . One notable
example of this is Santa Fe , New Mexico , whose $9.50 per hour minimum wage was the highest in the nation , until San Francisco increased its minimum wage to
$9.79 in 2009 . Another device to increase wages , living wage ordinances , generally apply only to businesses that are under contract to the local government
itself . Since 1984 , the purchasing power of the federal minimum wage has decreased .
</item 8>

<item 9>
U.S. employers generally must pay the highest applicable federal, state, or local minimum wage. The federal rate has been $7.25 per hour since July 2009; in
January 2018, 29 states paid more, with Washington highest at $11.50. The federal minimum’s inflation-adjusted peak was $11.53 in 1968, and its purchasing power
has declined since 1984. Some states and cities index wages to inflation. Exceptions include tipped workers (
</item 9>

<item 10>
Minimum wage in the United States
Some politicians in the United States have advocated linking the minimum wage to the Consumer Price Index , thereby increasing the wage automatically each year
based on increases to the Consumer Price Index . So far , Ohio , Oregon , Missouri , Vermont and Washington have linked their minimum wages to the consumer
price index . Minimum wage indexing also takes place each year in Florida , San Francisco , California , and Santa Fe , New Mexico . The federal minimum wage in
the United States was reset to its current rate of $7.25 per hour in July 2009 . Some U.S. territories ( such as American Samoa ) are exempt . Some types of
labor are also exempt : employers may pay tipped labor a minimum of $2.13 per hour , as long as the hour wage plus tip income equals at least the minimum wage .
Persons under the age of 20 may be paid $4.25 an hour for the first 90 calendar days of employment ( sometimes known as a youth , teen , or training wage )
unless a higher state minimum exists .
</item 10>

<item 11>
Minimum wage in the United States
The minimum wage established by the federal government may be paid to newly hired individuals during their first 90 calendar days of employment , students
employed by colleges and universities , and individuals under 18 years of age . Low - paying occupations , 2006 and 2009 ( edit ) Jobs that a minimum wage is
most likely to directly affect are those that pay close to the minimum . According to the May 2006 National Occupational Employment and Wage Estimates , the
four lowest - paid occupational sectors in May 2006 ( when the federal minimum wage was $5.15 per hour ) were the following : Sector Workers employed Median
wage Mean wage Mean annual Food preparation and serving related occupations 11,029,280 $7.90 $8.86 $18,430 Farming , fishing , and forestry occupations 450,040
$8.63 $10.49 $21,810 Personal care and service occupations 3,249,760 $9.17 $11.02 $22,920 Building and grounds cleaning and maintenance occupations 4,396,250
$9.75 $10.86 $22,580 Two years later , in May 2008 , when the federal minimum wage was $5.
</item 11>

<item 12>
Minimum wage in the United States
Jump up ^ Vivien. , Hart , ( 2001 ) . Bound by Our Constitution : Women , Workers , and the Minimum Wage . Princeton : Princeton University Press . p. 68 . ISBN
9781400821563 . OCLC 700688619 . ^ Jump up to : William P. Quigley , `` ' A Fair Day 's Pay For A Fair Day 's Work ' : Time to Raise and Index the Minimum Wage
'' , 27 St. Mary 's L.J. 513 , 516 ( 1996 ) ^ Jump up to : Skocpol , Theda ( 1992 - 01 - 01 ) . `` Chapter 7 : Safeguarding the `` Mothers of the Race '' :
Protective Legislation for Women Workers `` . Protecting soldiers and mothers : the political origins of social policy in the United States . Belknap Press of
Harvard University Press . ISBN 9780674717657 . ^ Jump up to : `` CPI Inflation Calculator '' . U.S. Bureau of Labor Statistics . Retrieved 21 August 2017 .
</item 12>

<item 13>
Minimum wage in the United States
Federal ( edit ) Type Min . wage ( $ / h ) Notes Tipped $2.13 The Fair Labor Standards Act of 1938 has been requiring a minimum wage of $2.13 for tipped workers
with the expectation that wages plus tips total no less than $7.25 per hour since September 1 , 1991 . The employer must pay the difference if total income does
not add up to $7.25 per hour . Non-tipped $7.25 Per the Fair Minimum Wage Act of 2007 ( FMWA ) since July 24 , 2009 . Youth $4.25 The Fair Labor Standards Act
has since September 1 , 1996 allowed for persons under the age of 20 to be paid $4.25 for the first 90 calendar days of their employment . State ( edit ) The
average US minimum wage per capita ( 2017 ) is $8.49 based on the population size of each state and generally represents the average minimum wage experienced by
a person working in one of the fifty US states . Cities , counties , districts , and territories are not included in the calculation .
</item 13>

<item 14>
Minimum wage in the United States
May 2006 . Retrieved 2013 - 10 - 06 . ^ Jump up to : `` National Occupational Employment and Wage Estimates United States '' . US Bureau of Labor Statistics .
May 2008 . Retrieved 2013 - 10 - 06 . Jump up ^ `` National Occupational Employment and Wage Estimates United States '' . US Bureau of Labor Statistics . May
2009 . Retrieved 2013 - 10 - 06 . External links ( edit ) Minimum wage in the United States at Curlie ( based on DMOZ ) Federal Minimum Wage . United States
Department of Labor Wage and Hour Division . Minimum Wages for Tipped Employees . United States Department of Labor Wage and Hour Division . History of Federal
Minimum Wage United States Department of Labor Wage and Hour Division . U.S. Minimum Wage History . Oregon State University -- Wealth and Poverty ( Anth 484 ) .
Last updated December 26 , 2012 . Maps and charts of minimum wage vs. housing costs - National Low Income Housing Coalition ( advocacy group ) United States
state - related lists List of states and territories of the United States Demographics
</item 14>

<item 15>
Minimum wage in the United States
However , the Court did not extend this principle to minimum wage laws , considering the latter as interfering with the ability of employers to freely negotiate
wage contracts with employees . In 1933 , the Roosevelt administration made the first attempt at establishing a national minimum wage , when a $0.25 per hour
standard was set as part of the National Industrial Recovery Act . However , in the 1935 court case Schechter Poultry Corp. v. United States ( 295 U.S. 495 ) ,
the US Supreme Court declared the act unconstitutional , and the minimum wage was abolished . In 1938 , the minimum wage was re-established pursuant to the Fair
Labor Standards Act , once again at $0.25 per hour ( $4.78 in 2017 dollars ) . In 1941 , the Supreme Court upheld the Fair Labor Standards Act in United States
v. Darby Lumber Co. , holding that Congress had the power under the Commerce Clause to regulate employment conditions .
</item 15>

<item 16>
A reference list on U.S. minimum-wage laws cites state labor agencies, statutes, and news reports, with records from 2013–2017. It highlights Chicago’s planned
$13 wage, St. Louis’s $11 minimum upheld by Missouri’s Supreme Court but later subject to reversal, Nebraska’s 2014 wage-increase initiative, and wage hikes
approved in four Republican-led states.
</item 16>

<item 17>
Minimum wage in the United States
, holding that Congress had the power under the Commerce Clause to regulate employment conditions . The 1938 minimum wage law only applied to `` employees
engaged in interstate commerce or in the production of goods for interstate commerce , '' but in amendments in 1961 and 1966 , the federal minimum wage was
extended ( with slightly different rates ) to employees in large retail and service enterprises , local transportation and construction , state and local
government employees , as well as other smaller expansions ; a grandfather clause in 1990 drew most employees into the purview of federal minimum wage policy ,
which now set the wage at $3.80 . 21st century ( edit ) Legislation ( edit ) Play media An opinion video from the Economic Policy Institute about working for
the tipped minimum wage of $2.13 per hour . In 2006 , voters in six states ( Arizona , Colorado , Missouri , Montana , Nevada , and Ohio ) approved statewide
increases in the state minimum wage . The amounts of these increases ranged from $1 to $1.70 per hour and all increases were designed to annually index to
inflation .
</item 17>

<item 18>
Minimum wage in the United States
20th century ( edit ) In 1910 , in conjunction with advocacy work led by Florence Kelley of the National Consumer League , the Women 's Trade Union League (
WTLU ) of Massachusetts under the leadership of Elizabeth Evans took up the cause of minimum wage legislation in Massachusetts . Over the next two years , a
coalition of social reform groups and labor advocates in Boston pushed for minimum wage legislation in the state . In 1912 , Massachusetts passed the first
American minimum wage legislation , which established a state commission for recommending non-compulsory minimum wages for women and children . Within eight
years , at least thirteen U.S. states and the District of Columbia would pass minimum wage laws , with pressure being placed on state legislatures by the
National Consumers League in a coalition with other women 's voluntary associations and organized labor . The United States Supreme Court of the Lochner era
consistently invalidated compulsory minimum wage laws . Advocates for these minimum wage laws hoped that they would be upheld under the precedent of Muller v.
Oregon , which upheld maximum working hours laws for women on the grounds that women required special protection that men did not .
</item 18>

<item 19>
Minimum wage in the United States
www.bls.gov . Retrieved 2017 - 12 - 14 . Feb , 1968 -- $1.60 converted to Dec , 2017 dollars = = > $11.53 Jump up ^ `` Minimum Wage - Wage and Hour Division (
WHD ) - U.S. Department of Labor '' . www.dol.gov . Retrieved 2017 - 12 - 14 . Jump up ^ `` Working for $7.25 an Hour : Exploring the Minimum Wage Debate '' .
www.rand.org . Wenger , Jeffrey B. Retrieved 2017 - 12 - 14 . Jump up ^ `` Low - wage workers will get paid more in 18 states in 2018 -- but they could earn
much more if the federal minimum wage had kept up with the economy '' . Business Insider . Retrieved 2017 - 12 - 21 . ^ Jump up to : 5 facts about the minimum
wage Drew DeSilver , Pew Research Center , January 4 , 2017 Jump up ^ `` Characteristics of minimum wage workers , 2015 : BLS Reports : U.S.
</item 19>

<item 20>
Minimum wage in the United States
( 1913 ) . `` The Minimum Wage in Great Britain and Australia '' . The Annals of the American Academy of Political and Social Science . 48 : 26 . Jump up ^
Vivien. , Hart , ( 2001 ) . Bound by Our Constitution : Women , Workers , and the Minimum Wage . Princeton : Princeton University Press . p. 67 . ISBN
9781400821563 . OCLC 700688619 . Jump up ^ Webb , Sidney ( 1912 ) . `` The Economic Theory of a Legal Minimum Wage '' . Journal of Political Economy. 20 ( 10 )
: 973 . Jump up ^ Starr , Gerald ( 1993 ) . Minimum wage fixing : an international review of practices and problems ( 2nd impression ( with corrections ) ed . )
. Geneva : International Labour Office . p. 1 . ISBN 9789221025115 . Jump up ^ Hammond , Matthew B. ( 1913 ) . `` The Minimum Wage in Great Britain and
Australia '' . The Annals of the American Academy of Political and Social Science .
</item 20>
=== END ITEM id=daeb2db7db3aaa02 ===

=== ITEM id=fb3e45fcfd806ae5 ===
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
Lanthanum and actinium are sometimes considered the remaining members of group 3 . In their most commonly encountered tripositive ion forms , these elements do
not possess any partially filled f - orbitals , thus continuing the scandium -- yttrium -- lanthanum -- actinium trend , in which all the elements have
relationship similar to that of elements of the calcium -- strontium -- barium -- radium series , the elements ' left neighbors in s - block . However ,
different behavior is observed in other d - block groups , especially in group 4 , in which zirconium , hafnium and rutherfordium share similar chemical
properties lacking a clear trend . It has however been argued that this is irrelevant because the principle of increasing basicity down the table is more
fundamental , and because the behavior of the group 3 elements is more similar to their s - block neighbors than their d - block neighbors . In other tables ,
lutetium and lawrencium are classified as the remaining members of group 3 . In these tables , lutetium and lawrencium end ( or sometimes succeed ) the
lanthanide and actinide series , respectively .
</item 1>

<item 2>
Group 3 element
Characteristics ( edit ) Chemical ( edit ) Electron configurations of the group 3 elements Z Element Electron configuration 21 scandium 2 , 8 , 9 , 2 39 yttrium
2 , 8 , 18 , 9 , 2 57 lanthanum 2 , 8 , 18 , 18 , 9 , 2 89 actinium 2 , 8 , 18 , 32 , 18 , 9 , 2 Like other groups , the members of this family show patterns in
their electron configurations , especially the outermost shells , resulting in trends in chemical behavior . However , lawrencium is an exception , since its
last electron is transferred to the 7p subshell due to relativistic effects . Most of the chemistry has been observed only for the first three members of the
group ; chemical properties of both actinium and especially lawrencium are not well - characterized . The remaining elements of the group ( scandium , yttrium ,
lutetium ) are reactive metals with high melting points ( 1541 ° C , 1526 ° C , 1652 ° C respectively ) .
</item 2>

<item 3>
Group 3 element
large cells 32 - column , large cells Alternative Alternatives Janet 's left step table Extended Extension beyond the 7th period Fricke model large cells Pyykkö
model Sets of elements By periodic table structure Groups 1 ( Alkali metals ) 2 ( Alkaline earth metals ) 5 6 7 8 9 10 11 12 13 14 15 ( Pnictogens ) 16 (
Chalcogens ) 17 ( Halogens ) 18 ( Noble gases ) Periods 5 6 7 8 + Aufbau Fricke Pyykkö Blocks s - block p - block d - block f - block g - block Aufbau principle
By metallicity Metals Alkali metals Alkaline earth metals Lanthanides Actinides Transition metals Post-transition metals Metalloids Lists of metalloids by
source Dividing line Nonmetals Reactive nonmetals Noble gases Other sets Nutritional elements Platinum - group metals ( PGM ) Rare - earth elements Refractory
metals Precious metals Coinage metals Noble metal Heavy metals Native metals Transuranium elements Transactinide elements Major actinides Minor actinides
Elements Lists By :
</item 3>

<item 4>
Group 3 element
In terms of chemical behaviour , and trends going down group 3 for properties such as melting point , electronegativity and ionic radius , scandium , yttrium ,
lanthanum and actinium are similar to their group 1 -- 2 counterparts . In this variant , the number of f electrons in the most common ( trivalent ) ions of the
f - block elements consistently matches their position in the f - block . For example , the f - electron counts for the trivalent ions of the first three f -
block elements are Ce 1 , Pr 2 and Nd 3 . Occurrence ( edit ) Scandium , yttrium , lanthanum , and lutetium tend to occur together with the other lanthanides (
except promethium ) in the Earth 's crust , and are often harder to extract from their ores .
</item 4>

<item 5>
Group 3 element
If lanthanum and actinium are considered group 3 elements , then element 121 , unbiunium ( Ubu ) , should be the fifth group 3 element . The element is
calculated have electronic configuration of ( Og ) 8s 8p , which is not associated with transition metals , without having a partially filled d - subshell . No
experiments have been performed to create unpenttrium , unbiunium or any element that could be considered the next group 3 element ; however , unbiunium is the
element with the lowest atomic number that has not been tried to be created and thus has chances to be , while unpenttrium , unpentpentium or any other element
considered if preceded by lawrencium is very unlikely to be created due to drip instabilities that imply that the periodic table ends soon after the island of
stability at unbihexium .
</item 5>

<item 6>
Group 3 element
Jump up ^ Greenwood , N.N. ; Harrington , T.J. ( 1973 ) . The chemistry of the transition elements . Oxford : Clarendon Press . p. 50 . ISBN 0 - 19 - 855435 - 4
. Jump up ^ Aylward , G. ; Findlay , T. ( 2008 ) . SI chemical data ( 6th ed . ) . Milton , Queensland : John Wiley & Sons . ISBN 978 - 0 - 470 - 81638 - 7 .
Jump up ^ Wiberg , N. ( 2001 ) . Inorganic Chemistry . San Diego : Academic Press . p. 119 . ISBN 0 - 12 - 352651 - 5 . Jump up ^ Wulfsberg , G. ( 2006 ) . ``
Periodic table : Trends in the properties of the elements '' . Encyclopedia of Inorganic Chemistry . New York : John Wiley & Sons . p. 3 .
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
Elements.vanderkrogt.net . Retrieved 23 June 2016 . ^ Jump up to : Greenwood and Earnshaw , p. 1424 Jump up ^ Weeks , Mary Elvira ( 1932 ) . `` The Discovery of
the Elements : XI . Some Elements Isolated with the Aid of Potassium and Sodium : Zirconium , Titanium , Cerium and Thorium '' . The Journal of Chemical
Education . 9 ( 7 ) : 1231 -- 1243 . Bibcode : 1932JChEd ... 9.1231 W . doi : 10.1021 / ed009p1231 . Jump up ^ See : ( Berzelius ) ( 1839 ) `` Nouveau métal ''
( New metal ) , Comptes rendus , 8 : 356 -- 357 . From p.
</item 8>

<item 9>
Group 3 element
element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium Uranium Neptunium Plutonium Americium Curium Berkelium
Californium Einsteinium Fermium Mendelevium Nobelium Lawrencium Rutherfordium Dubnium Seaborgium Bohrium Hassium Meitnerium Darmstadtium Roentgenium Copernicium
Nihonium Flerovium Moscovium Livermorium Tennessine Oganesson alkaline earth metals ← → group 4 IUPAC group number Name by element scandium group CAS group
number ( US , pattern A-B-A ) IIIB old IUPAC number ( Europe , pattern A-B ) IIIA ↓ Period Scandium ( Sc ) 21 Transition metal 5 Yttrium ( Y ) 39 Transition
metal 6 Lanthanum ( La * ) 57 Lanthanide 7 Actinium ( Ac * ) 89 Actinide * Whether the elements lutetium ( Lu ) and lawrencium ( Lr ) , in period 6 and 7 , are
in group 3 is disputed .
</item 9>

<item 10>
Group 3 element
So far , no experiments were conducted to synthesize any element that could be the next group 3 element ; if lutetium and lawrencium are considered to be group
3 elements , then the next element in the group should be element 153 , unpenttrium ( Upt ) . However , after element 120 , filling electronic configurations
stops obeying Aufbau principle . According to the principle , unpenttrium should have an electronic configuration of ( Og ) 8s 5g 6f 7d and filling the 5g -
subshell should be stopped at element 138 . However , the 7d - orbitals are calculated to start being filled on element 137 , while the 5g - subshell closes
only at element 144 , after filling of 7d - subshell begins . Therefore , it is hard to calculate which element should be the next group 3 element .
Calculations suggest that unpentpentium ( Upp , element 155 ) could also be the next group 3 element .
</item 10>

<item 11>
Group 3 element
Group 3 element - wikipedia Group 3 element Jump to : navigation , search For the other group formerly named Group III ( boron group ) , see Group 13 element .
Group 3 in the periodic table Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium Magnesium Aluminium Silicon Phosphorus Sulfur
Chlorine Argon Potassium Calcium Scandium Titanium Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine Krypton
Rubidium Strontium Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium Rhodium Palladium Silver Cadmium Indium Tin Antimony Tellurium Iodine Xenon Caesium
Barium Lanthanum Cerium Praseodymium Neodymium Promethium Samarium Europium Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium Lutetium Hafnium
Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury ( element ) Thallium Lead Bismuth Polonium Astatine Radon Francium Radium
</item 11>

<item 12>
Group 3 element
in period 6 and 7 , are in group 3 is disputed . The grouping used in this article places La and Ac in group 3 , which is the most common form . For other
groupings , see group 3 borders . Legend primordial element synthetic element Atomic number color : black = solid Group 3 is a group of elements in the periodic
table . This group , like other d - block groups , should contain four elements , but it is not agreed what elements belong in the group . Scandium ( Sc ) and
yttrium ( Y ) are always included , but the other two spaces are usually occupied by lanthanum ( La ) and actinium ( Ac ) , or by lutetium ( Lu ) and lawrencium
( Lr ) ; less frequently , it is considered the group should be expanded to 32 elements ( with all the lanthanides and actinides included ) or contracted to
contain only scandium and yttrium . When the group is understood to contain all of the lanthanides , its trivial name is the rare - earth metals .
</item 12>

<item 13>
Group 3 element
ISBN 0 - 19 - 850341 - 5 . Links to related articles ( edit ) ( hide ) Periodic table ( Large cells ) 5 6 7 8 9 10 11 12 13 14 15 16 17 18 He Li Be O Ne Na Mg
Al Si Cl Ar Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr 5 Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te Xe 6 Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm
Yb Lu Hf Ta Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn 7 Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og Alkali metal
Alkaline earth metal Lanthanide Actinide Transition metal Post - ​ transition metal Metalloid Reactive nonmetal Noble gas Unknown chemical properties Periodic
table Periodic table forms Standard 18 - column 18 - column ,
</item 13>

<item 14>
Group 3 element
Exclusion of all elements is based on properties of earlier actinides , which show a much wider variety of chemistry ( for instance , in range of oxidation
states ) within their series than the lanthanides , and comparisons to scandium and yttrium are even less useful . However , these elements are destabilized ,
and if they were stabilized to more closely match chemistry laws , they would be similar to lanthanides as well . Also , the later actinides from californium
onwards behave more like the corresponding lanthanides , with only the valence + 3 ( and sometimes + 2 ) shown . In 2015 , IUPAC initiated a project to decide
... group 3 of the periodic table as consisting either of the elements Sc , Y , Lu and Lr , or the elements Sc , Y , La and Ac . -- IUPAC , The project is led
by Eric Scerri . Apparently , group 3 comprising 32 elements ( as older periodic tables show ) is not considered . The La and Ac variant remains the most common
in the literature , despite some calls for a change to the Lu and Lr variant .
</item 14>

<item 15>
Group 3 element
elements Transactinide elements Major actinides Minor actinides Elements Lists By : Abundance ( in humans ) Atomic properties Nuclear stability Production
Symbol Properties Atomic weight Crystal structure Electron affinity Electron configuration Electronegativity Allen Pauling Goldschmidt classification Maximum
valence Data pages Abundance Atomic radius Boiling point Critical point Density Elasticity Electrical resistivity Electron affinity Electron configuration
Electronegativity Hardness Heat capacity Heat of fusion Heat of vaporization Ionization energy Melting point Oxidation state Speed of sound Thermal conductivity
Thermal expansion coefficient Vapor pressure History Element discoveries Mendeleev 's predictions Naming Etymology controversies places scientists in East Asia
See also IUPAC nomenclature systematic element name Trivial name Dmitri Mendeleev Book Chemistry Portal Group 3 elements Scandium Sc Atomic Number : 21 Atomic
Weight : 44.955912 Melting Point : 1812 K Boiling Point : 3109 K Specific mass : 2.989 g / cm Electronegativity : 1.36 Yttrium Y Atomic Number : 39 Atomic
Weight : 88.90585 Melting Point : 1799 K Boiling Point : 3609 K Specific mass : 4.
</item 15>

<item 16>
Group 3 element
( 3d'4s2 ) Scandium and its analogous are the first d - elements of thair period i.e. they are the first whose d - subs - hell of the penultimate shell being to
be filled the presency of just one electron in the d - state accounts for the stabiliry oxidation state of III in scandium and its analogous . the stable
co-ordonationv number increases in the transition from scandium to yttrium and References ( edit ) Jump up ^ van der Krogt , Peter . `` 39 Yttrium --
Elementymology & Elements Multidict '' . Elements.vanderkrogt.net . Retrieved 2008 - 08 - 06 . Jump up ^ Emsley 2001 , p. 496 Jump up ^ Gadolin , Johan ( 1794 )
. `` Undersökning af en svart tung Stenart ifrån Ytterby Stenbrott i Roslagen '' . Kongl . Vetenskaps Academiens Nya Handlingar ( in Swedish ) . 15 : 137 -- 155
.
</item 16>

<item 17>
Group 3 element
. Dordrecht , The Netherlands : Springer Science + Business Media . ISBN 1 - 4020 - 3555 - 1 . Jump up ^ Pyykkö , Pekka ( 2011 ) . `` A suggested periodic table
up to Z ≤ 172 , based on Dirac -- Fock calculations on atoms and ions '' . Physical Chemistry Chemical Physics. 13 ( 1 ) : 161 -- 8 . Bibcode : 2011PCCP ... 13
... 161P . doi : 10.1039 / c0cp01575j . PMID 20967377 . Jump up ^ van der Krogt , Peter . `` Elementymology & Elements Multidict '' . Elements.vanderkrogt.net .
Retrieved 4 July 2011 . Jump up ^ Seaborg , G.T. ( c. 2006 ) . `` transuranium element ( chemical element ) '' . Encyclopædia Britannica . Retrieved 2010 - 03 -
16 .
</item 17>

<item 18>
Group 3 element
Three group 3 elements occur naturally , scandium , yttrium , and either lanthanum or lutetium . Lanthanum continues the trend started by two lighter members in
general chemical behavior , while lutetium behaves more similarly to yttrium . While the choice of lutetium would be in accordance with the trend for period 6
transition metals to behave more similarly to their upper periodic table neighbors , the choice of lanthanum is in accordance with the trends in the s - block ,
which the group 3 elements are chemically more similar to . They all are silvery - white metals under standard conditions . The fourth element , either actinium
or lawrencium , has only radioactive isotopes . Actinium , which occurs only in trace amounts , continues the trend in chemical behavior for metals that form
tripositive ions with a noble gas configuration ; synthetic lawrencium is calculated and partially shown to be more similar to lutetium and yttrium . So far ,
no experiments have been conducted to synthesize any element that could be the next group 3 element .
</item 18>

<item 19>
Group 3 element
^ Jump up to : Barbalace , Kenneth . `` Periodic Table of Elements '' . Environmental Chemistry.com . Retrieved 2007 - 04 - 14 . Jump up ^ `` WebElements
Periodic Table of the Elements '' . Webelements.com . Retrieved 2010 - 04 - 03 . Jump up ^ `` Periodic Table of the Elements '' . International Union of Pure
and Applied Chemistry ( IUPAC ) . Retrieved 2010 - 04 - 03 . ^ Jump up to : `` Visual Elements '' . Royal Society of Chemistry . Retrieved 4 July 2011 . Jump up
^ Dolg , Michael . `` Lanthanides and Actinides '' ( PDF ) . Max - Planck - Institut für Physik komplexer Systeme , Dresden , Germany . CLA01 . Retrieved 4 July
2011 . Jump up ^ IUPAC ( 2015 ) . `` The constitution of group 3 of the periodic table '' . Retrieved 2016 - 11 - 10 . Jump up ^ Greenwood , N.N.
</item 19>

<item 20>
Group 3 element
88.023001 . PMID 12005680 . Jump up ^ Corbett , J.D. ( 1981 ) . `` Extended metal - metal bonding in halides of the early transition metals '' . Acc . Chem.
Res. 14 ( 8 ) : 239 -- 246 . doi : 10.1021 / ar00068a003 . Jump up ^ Nikolai B. , Mikheev ; Auerman , L.N. ; Rumer , Igor A. ; Kamenskaya , Alla N. ; Kazakevich
, M.Z. ( 1992 ) . `` The anomalous stabilisation of the oxidation state 2 + of lanthanides and actinides '' . Russian Chemical Reviews . 61 ( 10 ) : 990 -- 998
. Bibcode : 1992RuCRv ... 61 ... 990M . doi : 10.1070 / RC1992v061n10ABEH001011 . Jump up ^ Kang , Weekyung ; Bernstein , E.R. ( 2005 ) .
</item 20>
=== END ITEM id=fb3e45fcfd806ae5 ===

=== ITEM id=a1420ce8b7acd53d ===
Gold sentences and facts:
Sentence 0: The plot is as follows : Kevin and his family decide to take a trip to Florida , but Kevin takes the wrong plane and ends up in New York City . He tries to make do with what he has , such as using his father 's credit card to stay at the Plaza Hotel , but is soon confronted by the Wet Bandits and must outrun and out - prank them again .
  Fact 0.0: Kevin and his family decide to take a trip to Florida.
  Fact 0.1: Kevin takes the wrong plane.
  Fact 0.2: Kevin ends up in New York City.
  Fact 0.3: Kevin tries to make do with what he has.
  Fact 0.4: Kevin uses his father's credit card to stay at the Plaza Hotel.
  Fact 0.5: Kevin is soon confronted by the Wet Bandits.
  Fact 0.6: Kevin must outrun and out-prank the Wet Bandits again.

Retrieved items:
<item 1>
Diary of a Wimpy Kid: The Getaway
They each wear some of the clothes in there ; they first head to the clubhouse , and then the putting green for golf . However , they are spotted by a security
guard , who escorts them out of the green . A family had reported them for wearing their missing clothes . They attempted a failed getaway with a golf cart ,
and are ultimately sent back to the hotel to return the clothes . They were also ejected from the hotel for theft , so they were forced to stay overnight at the
airport hotel . The next day , Susan refuses to leave the resort to leave on a high note . So they sneak in . They skip the pool and then find Rodrick 's
girlfriend with a man named Rodrigo . They go back to the beach , and scavenge for food by distracting others and then eating their food . They go to take one
more photo , but are spotted by the family who they took clothes from . The Heffleys try to escape the resort . Greg heads for the beach and windsurfs away . He
gets stuck in the dolphin swimming area , but is chased back to shore by security .
</item 1>

<item 2>
Home Alone 2: Lost in New York
Contents ( hide ) 1 Plot 2 Cast 2.1 Main cast 2.2 The McCallister family 2.3 Other characters 3 Release 3.1 Marketing 3.2 Box office 3.3 Critical reception 3.4
Home media 3.5 Social Media 4 Music 4.1 Original Score 4.2 Original Soundtrack Album 4.3 The Deluxe Edition 5 Novelization 6 Sequels 7 See also 8 References 9
External links Plot ( edit ) In Chicago , the McCallister family is preparing for a Christmas vacation in Miami . On the night before their departure , the
entire family gathers at Peter and Kate 's home , where their youngest son , Kevin , sees Florida as contradictory to Christmas , on his opinion of the lack of
Christmas trees in Florida . During the school Christmas pageant , Kevin 's older brother Buzz humiliates him during his solo , causing Kevin to retaliate ,
thereby ruining the performance .
</item 2>

<item 3>
After Buzz’s insincere apology and another rushed airport morning, Kevin is accidentally separated from his family and flies to New York with Peter’s wallet and
money. He checks into the Plaza using Peter’s credit card, explores the city, donates to a children’s hospital, and befriends a lonely pigeon lady. He discovers
escaped burglars Harry and Marv plan to rob the toy store, then lures them to his uncle’s vacant townhouse and traps them. The pigeon lady helps stop them
</item 3>

<item 4>
Home Alone 2: Lost in New York
While Buzz fakes an apology to Kevin in front of the McCallisters ( who are convinced it is sincere ) , Kevin refuses to apologize to Buzz and storms to the
third floor of the house . Prior to the pageant , Peter has unknowingly caused the alarm clock to reset ; consequently , the family once again oversleeps . In
the confusion they have to rush to reach the airport on time , Kevin falls behind everyone else , and mistakenly boards a flight bound for New York City while
trying to replace the batteries for a Talkboy , carrying Peter 's bag containing his wallet and a large amount of money ; upon arrival in Miami , Kate realizes
that Kevin is missing again . In New York , Kevin tours the city and meets a homeless woman tending to pigeons at Central Park , where he runs off . Kevin goes
to the Plaza Hotel , where he tantalizes the staff into checking in with Peter 's credit card . On Christmas Eve , Kevin tours the city in a limousine and
visits a toy store where he meets its philanthropic owner , Mr. Duncan .
</item 4>

<item 5>
Season four brings Irish relatives and reveals Tinny’s father is prisoner Kevin Crocker, whom she seeks out. Jake rebuilds his relationship with Leslie, rescues
her from a kidnapper, and supports her after her father dies. Tinny grows closer to Crocker, worrying Jake; Jake is kidnapped and nearly burned alive. After a
car accident causes strange dreams, Jake and Crocker join forces to rescue Tinny. In season five, Jake is kidnapped, and Tinny is suspended for helping him
</item 5>

<item 6>
*Home Alone 2: Lost in New York* is a 1992 American Christmas comedy-adventure sequel in the *Home Alone* franchise. Directed by Chris Columbus, written and
produced by John Hughes, and scored by John Williams, it is set in Chicago, Miami, and New York City and was filmed in Chicago, Los Angeles, and New York City.
</item 6>

<item 7>
Home Alone 2: Lost in New York
Mom ( 1983 ) National Lampoon 's Vacation ( 1983 ) Nate and Hayes ( 1983 ) National Lampoon 's European Vacation ( 1985 ) Pretty in Pink ( 1986 ) Some Kind of
Wonderful ( 1987 ) The Great Outdoors ( 1988 ) National Lampoon 's Christmas Vacation ( 1989 ) Home Alone ( 1990 ) Career Opportunities ( 1991 ) Dutch ( 1991 )
Beethoven ( 1992 ) Home Alone 2 : Lost in New York ( 1992 ) Dennis the Menace ( 1993 ) Baby 's Day Out ( 1994 ) Miracle on 34th Street ( 1994 ) 101 Dalmatians (
1996 ) Flubber ( 1997 ) Home Alone 3 ( 1997 ) Reach the Rock ( 1998 ) Just Visiting ( 2001 ) Maid in Manhattan ( 2002 , story ) Drillbit Taylor ( 2008 ,
original character ) Related Do n't You Forget About Me ( 2009 documentary ) Retrieved from `` https://en.wikipedia.org/w/index.
</item 7>

<item 8>
*Home Alone 2: Lost in New York* is the 1992 sequel starring Macaulay Culkin as Kevin McCallister, with Joe Pesci and Daniel Stern returning as the Sticky
Bandits. After accidentally boarding the wrong plane, Kevin ends up alone in New York, stays at the Plaza Hotel using his father’s credit card, and faces the
burglars again. Filmed in Chicago, Illinois, New York, and Los Angeles, it earned $359 million worldwide on a
</item 8>

<item 9>
Home Alone 2: Lost in New York
The film was released on Blu - ray in 2009 with no special features , and was released alongside Home Alone in a collection pack the following year . The film
was reissued again on DVD and Blu - ray in 2013 and 2015 . After the September 11 attacks of 2001 , a scene of Kevin visiting the observation deck of the
original World Trade Center was edited out of the film . Social media ( edit ) Achieving cult status , the film has been parodied on multiple social media
websites with both fan - fiction and parodies . Music ( edit ) John Williams returned from the first installment to score Home Alone 2 . While the film featured
the first film 's theme song `` Somewhere in My Memory '' , it also contained its own theme entitled `` Christmas Star '' . Two soundtrack albums of the film
were released on November 20 , 1992 , with one featuring Williams ' score and the other featuring contemporary Christmas songs featured in the film . Ten years
later , a 2 - disc Deluxe Edition of the film score soundtrack was released .
</item 9>

<item 10>
Home Alone 2: Lost in New York
Duncan . Kevin learns that the proceeds from the store 's Christmas sales will be donated to a children 's hospital . Kevin donates $20 to the hospital . As a
token of appreciation , Mr. Duncan offers Kevin a pair of ceramic turtledoves as a gift , instructing him to give one to another person as a sign of eternal
friendship . After running into Harry and Marv , who have recently escaped from prison and are now called `` The Sticky Bandits '' , Kevin retreats to the Plaza
Hotel . The hotel 's concierge , Mr. Hector , confronts Kevin about the credit card , which has been reported stolen . Kevin flees after evading Mr. Hector ,
but is captured by Harry and Marv . The duo discuss plans for breaking into the toy store that night . Kevin manages to escape by pinching a woman in front of
him , which results in the woman attacking the duo . Kevin 's family travels to New York after tracking the whereabouts of the stolen credit card , and Kate
searches the city for Kevin .
</item 10>

<item 11>
*Home Alone 2: Lost in New York* (1992), directed by Chris Columbus, written/produced by John Hughes, and scored by John Williams, stars Macaulay Culkin as
Kevin, stranded in New York and pursued by the Sticky Bandits. It earned $359 million worldwide. Its soundtrack features Williams’s score and Christmas songs;
expanded editions added cues. Home video releases followed in 2009–15, with a World Trade Center scene later removed. The text also
</item 11>

<item 12>
Home Alone 2: Lost in New York
Peter suddenly calls out , `` Kevin , you spent $967 on room service ? ! '' at which point Kevin runs off . Cast ( edit ) Main cast ( edit ) Macaulay Culkin as
Kevin McCallister Joe Pesci as Harry Lime Daniel Stern as Marv Merchants The McCallister family ( edit ) Catherine O'Hara as Kate McCallister John Heard as
Peter McCallister Devin Ratray as Buzz McCallister , Kevin 's brother who gets him into trouble Kieran Culkin ( Macaulay Culkin 's younger brother ) as Fuller
McCallister Gerry Bamman as Frank McCallister , Kevin 's uncle Hillary Wolf as Megan McCallister Maureen Elisabeth Shay ( who replaces Angela Goethals ) as
Linnie McCallister Mike Maronna as Jeff McCallister Terrie Snell as Leslie McCallister , Kevin 's aunt Jedidiah Cohen as Rod McCallister Senta Moses as Tracy
McCallister Daiana Campeanu as Sondra McCallister Anna Slotky as Brooke McCallister Other characters ( edit ) Brenda Fricker as the Pigeon Lady Tim Curry as Mr.
</item 12>

<item 13>
Home Alone 2: Lost in New York
Disc One Home Alone ( Main Title ) ( 2 : 07 ) This Year 's Wish ( 1 : 47 ) We Overslept Again / Holiday Flight ( 3 : 19 ) Separate Vacations * ( 1 : 58 )
Arrival in New York * * ( 2 : 59 ) The Thieves Return ( 3 : 28 ) Plaza Hotel ( 3 : 04 ) Concierge ( 1 : 31 ) Distant Goodnights ( Christmas Star ) ( Lyrics by
Leslie Bricusse ) ( 2 : 05 ) A Day in the City ( : 59 ) Duncan 's Toy Store ( 2 : 41 ) Turtle Doves ( 1 : 29 ) To the Plaza , Presto ( 3 : 27 ) Race to the Room
/ Hot Pursuit ( 4 : 08 ) Haunted Brownstone ( 3 : 02 ) Appearance of the Pigeon Lady ( 3 : 21 ) Christmas at Carnegie Hall ( 5 : 15 ) O Come ,
</item 13>

<item 14>
Home Alone 2: Lost in New York
In the beginning of the novelization , a prologue , which ends up being Marv 's nightmare in prison , he and Harry sneak away from the cops and return to Kevin
's house to seek revenge on Kevin . Kevin bolts into the garage with Marv and Harry in hot pursuit . Harry and Marv end up triggering extra traps that Kevin had
set up in the garage . Kevin watches as Marv ends up triggering a trap where a running lawnmower falls on his head ( This was a trap featured in Home Alone 3 )
. Sequels ( edit ) Main article : Home Alone 3 A second sequel , Home Alone 3 , followed in 1997 . Two additional television movie sequels , Taking Back the
House and The Holiday Heist , would follow in 2002 and 2012 , respectively . See also ( edit ) List of films featuring fictional films References ( edit ) Jump
up ^ `` HOME ALONE 2 - LOST IN NEW YORK ( PG ) '' . British Board of Film Classification . November 4 , 2017 . Retrieved November 10 , 2015 .
</item 14>

<item 15>
Home Alone 2: Lost in New York
Meanwhile , Kevin goes to his uncle Rob 's townhouse , only to find the house vacant and undergoing renovations , while Rob and his family are in Paris . At
Central Park , he encounters and befriends the pigeon lady . They go to Carnegie Hall , where an orchestra is performing . The pigeon lady explains how her life
collapsed and how she dealt with it by taking care of the pigeons in the park . Kevin gives the pigeon lady some advice and promises that he will be her friend
. Kevin , after remembering what the bandits said , returns to the townhouse , and rigs it with numerous booby traps . Kevin arrives at the toy store during
Harry and Marv 's robbery and throws a brick through the window , setting off the store 's alarm . Kevin then lures the duo to the townhouse , where he springs
the traps and Harry and Marv suffer various injuries . When the duo chase Kevin around the townhouse , he escapes and calls the police .
</item 15>

<item 16>
Home Alone 2: Lost in New York
It is the second film in the Home Alone series and the sequel to Home Alone . Macaulay Culkin reprises his role as Kevin McCallister , while Joe Pesci and
Daniel Stern reprise their roles as the Wet Bandits , now known as the Sticky Bandits . Catherine O'Hara , John Heard , Rob Schneider , Tim Curry , and Brenda
Fricker are also featured . The plot is as follows : Kevin and his family decide to take a trip to Florida , but Kevin takes the wrong plane and ends up in New
York City . He tries to make do with what he has , such as using his father 's credit card to stay at the Plaza Hotel , but is soon confronted by the Wet
Bandits and must outrun and out - prank them again . The film was shot in Winnetka , Illinois ; O'Hare International Airport in Chicago ; Evanston , Illinois ;
and New York City ( which was star Culkin 's hometown at the time ) . The exterior of Duncan 's Toy Chest in New York City was filmed outside of the Rookery
Building in downtown Chicago .
</item 16>

<item 17>
Home Alone 2 was released on Blu-ray in 2009 without extras, included in a collection in 2010, and reissued on DVD/Blu-ray in 2013 and 2015. After 9/11, a scene
showing Kevin at the original World Trade Center observation deck was removed. The film gained cult status and inspired online parodies and fan fiction. John
Williams returned, reusing “Somewhere in My Memory” and introducing “Christmas Star.” Two soundtracks
</item 17>

<item 18>
Home Alone 2: Lost in New York
American Airlines again had product placement in the film with the McCallisters making their trip on the airline 's two Boeing 767 - 200s . In the first film ,
a McDonnell Douglas DC - 10 was used . For the release of the first two films on home video , the airline became a sponsor. . Coca - Cola products make several
appearances in the film , including in scenes when Kevin rides a limousine and when Kevin 's cousin Fuller wakes up at the Plaza Hotel . Notably , Pepsi
products appeared in the first Home Alone film instead . Box office ( edit ) Home Alone 2 opened to $31.1 million from 2,222 theaters , averaging $14,008 per
site . While it started off better than Home Alone , the final box office gross was much less . $173.6 million was taken in the United States and a total of
$359 million worldwide . The film was released in the United Kingdom on December 11 , 1992 , and topped the country 's box office that weekend .
</item 18>

<item 19>
Home Alone 2: Lost in New York
External links ( edit ) Wikiquote has quotations related to : Home Alone 2 : Lost in New York Home Alone 2 : Lost in New York on IMDb Home Alone 2 : Lost in New
York at the TCM Movie Database Home Alone 2 : Lost in New York at AllMovie Home Alone 2 : Lost in New York at Rotten Tomatoes Movie Locations Guide.com - Maps
and directions to Home Alone 2 Filming Locations Home Alone Films Home Alone ( 1990 ) Home Alone 2 : Lost in New York ( 1992 ) Home Alone 3 ( 1997 ) Home Alone
4 ( 2002 ) Home Alone : The Holiday Heist ( 2012 ) Video games Home Alone ( 1991 ) Home Alone 2 : Lost in New York ( 1992 ) Home Alone ( 2006 ) Miscellaneous
Home Alone : Original Motion Picture Soundtrack Talkboy Chris Columbus Directed Adventures in Babysitting ( 1987 ) Heartbreak Hotel ( 1988 ) Home Alone ( 1990 )
Only the Lonely ( 1991 ) Home Alone 2 : Lost in New York ( 1992 ) Mrs.
</item 19>

<item 20>
Home Alone 2: Lost in New York
When the duo chase Kevin around the townhouse , he escapes and calls the police . Harry and Marv catch him and take him down to Central Park to kill him , but
the pigeon lady sneaks in and throws birdseed on the duo , and the pigeons storm in to incapacitate them . Kevin sets off fireworks he had bought earlier to
signal the police . The police arrive and arrest the bandits . At the toy store , Mr. Duncan finds a note from Kevin attached to the brick , explaining about
what happened . Kate , still searching for Kevin on foot , remembers his fondness for Christmas trees . After observing Kevin making a wish at the Rockefeller
Center Christmas Tree , Kate meets him there , and they reconcile . On Christmas Day , a truckload of gifts arrive at the McCallisters ' hotel room from the toy
store . Kevin and Buzz reconcile , and Buzz allows him to open up the first present . Kevin goes to Central Park to give the pigeon lady the second turtledove .
At the Plaza , Buzz receives the bill for Kevin 's stay from Cedric and shows it to Peter .
</item 20>
=== END ITEM id=a1420ce8b7acd53d ===
