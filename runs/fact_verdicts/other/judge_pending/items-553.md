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

=== ITEM id=e7c85f96cd153343 ===
Gold sentences and facts:
Sentence 0: The Director of the United States Mint is the head of the United States Mint . The position is currently vacant . Since January 20 , 2017 , the senior career official at the Mint has been Acting Principal Deputy Director David Motl .
  Fact 0.0: The Director of the United States Mint is the head of the United States Mint.
  Fact 0.1: The position of Director of the United States Mint is currently vacant.
  Fact 0.2: Since January 20, 2017, the senior career official at the Mint has been David Motl.
  Fact 0.3: David Motl is the Acting Principal Deputy Director.
Sentence 1: Name Assumed Office Left Office President Appointed By David Rittenhouse April 1792 June 1795 George Washington Henry William de Saussure July 1795 October 1795 Elias Boudinot October 1795 July 1805 Robert Patterson January 1806 July 1824 Thomas Jefferson Samuel Moore July 1824 July 1835 James Monroe Robert M. Patterson May 1835 July 1851 Andrew Jackson George Nicholas Eckert July 1851 April 1853 Millard Fillmore Thomas M. Pettit April 1853 May 1853 Franklin Pierce James Ross Snowden June 1853 May 1861 James Pollock May 1861 September 1866 Abraham Lincoln William Millward October 1866 April 1867 Andrew Johnson Henry Linderman April 1867 May 1869 James Pollock May 1869 March 1873 Ulysses S. Grant Henry Linderman April 1873 December 1878 Horatio C. Burchard February 1879 June 1885 Rutherford B. Hayes James P. Kimball July 1885 October 1889 Grover Cleveland Edward O. Leech October 1889 May 1893 Benjamin Harrison Robert E. Preston November 1893 February 1898 Grover Cleveland George E. Roberts February 1898 July 1907 William McKinley Frank A. Leach September 1907 August 1909 Theodore Roosevelt A. Piatt Andrew November 1909 June 1910 William Howard Taft George E. Roberts July 1910 November 1914 Robert W. Woolley March 1915 July 1916 Woodrow Wilson F.H. von Engelken September 1916 March 1917 Raymond T. Baker March 1917 March 1922 Frank Edgar Scobey March 1922 September 1923 Warren G. Harding Robert J. Grant November 1923 May 1933 Calvin Coolidge Nellie Tayloe Ross May 1933 April 1953 Franklin D. Roosevelt William H. Brett July 1954 January 1961 Dwight D. Eisenhower Eva Adams October 1961 August 1969 John F. Kennedy Mary Brooks September 1969 February 1977 Richard Nixon Stella Hackel Sims November 1977 April 1981 Jimmy Carter Donna Pope July 1981 August 1991 Ronald Reagan David J. Ryder September 1992 November 1993 George H.W. Bush Philip N. Diehl June 1994 March 2000 Bill Clinton Jay W. Johnson May 2000 August 2001 Henrietta H. Fore August 2001 August 2005 George W. Bush Edmund C. Moy September 2006 January 2011 David J. Ryder April 2018 Incumbent Donald Trump
  Fact 1.0: David Rittenhouse held the office of Director of the Mint from April 1792 to June 1795, appointed by George Washington.
  Fact 1.1: Henry William de Saussure held the office from July 1795 to October 1795.
  Fact 1.2: Elias Boudinot held the office from October 1795 to July 1805.
  Fact 1.3: Robert Patterson held the office from January 1806 to July 1824, appointed by Thomas Jefferson.
  Fact 1.4: Samuel Moore held the office from July 1824 to July 1835, appointed by James Monroe.
  Fact 1.5: Robert M. Patterson held the office from May 1835 to July 1851, appointed by Andrew Jackson.
  Fact 1.6: George Nicholas Eckert held the office from July 1851 to April 1853, appointed by Millard Fillmore.
  Fact 1.7: Thomas M. Pettit held the office from April 1853 to May 1853, appointed by Franklin Pierce.
  Fact 1.8: James Ross Snowden held the office from June 1853 to May 1861.
  Fact 1.9: James Pollock held the office from May 1861 to September 1866, appointed by Abraham Lincoln.
  Fact 1.10: William Millward held the office from October 1866 to April 1867, appointed by Andrew Johnson.
  Fact 1.11: Henry Linderman held the office from April 1867 to May 1869.
  Fact 1.12: James Pollock held the office from May 1869 to March 1873, appointed by Ulysses S. Grant.
  Fact 1.13: Henry Linderman held the office from April 1873 to December 1878.
  Fact 1.14: Horatio C. Burchard held the office from February 1879 to June 1885, appointed by Rutherford B. Hayes.
  Fact 1.15: James P. Kimball held the office from July 1885 to October 1889, appointed by Grover Cleveland.
  Fact 1.16: Edward O. Leech held the office from October 1889 to May 1893, appointed by Benjamin Harrison.
  Fact 1.17: Robert E. Preston held the office from November 1893 to February 1898, appointed by Grover Cleveland.
  Fact 1.18: George E. Roberts held the office from February 1898 to July 1907, appointed by William McKinley.
  Fact 1.19: Frank A. Leach held the office from September 1907 to August 1909, appointed by Theodore Roosevelt.
  Fact 1.20: A. Piatt Andrew held the office from November 1909 to June 1910.
  Fact 1.21: George E. Roberts held the office from July 1910 to November 1914, appointed by William Howard Taft.
  Fact 1.22: Robert W. Woolley held the office from March 1915 to July 1916, appointed by Woodrow Wilson.
  Fact 1.23: F.H. von Engelken held the office from September 1916 to March 1917.
  Fact 1.24: Raymond T. Baker held the office from March 1917 to March 1922.
  Fact 1.25: Frank Edgar Scobey held the office from March 1922 to September 1923, appointed by Warren G. Harding.
  Fact 1.26: Robert J. Grant held the office from November 1923 to May 1933, appointed by Calvin Coolidge.
  Fact 1.27: Nellie Tayloe Ross held the office from May 1933 to April 1953, appointed by Franklin D. Roosevelt.
  Fact 1.28: William H. Brett held the office from July 1954 to January 1961, appointed by Dwight D. Eisenhower.
  Fact 1.29: Eva Adams held the office from October 1961 to August 1969, appointed by John F. Kennedy.
  Fact 1.30: Mary Brooks held the office from September 1969 to February 1977, appointed by Richard Nixon.
  Fact 1.31: Stella Hackel Sims held the office from November 1977 to April 1981, appointed by Jimmy Carter.
  Fact 1.32: Donna Pope held the office from July 1981 to August 1991, appointed by Ronald Reagan.
  Fact 1.33: David J. Ryder held the office from September 1992 to November 1993, appointed by George H.W. Bush.
  Fact 1.34: Philip N. Diehl held the office from June 1994 to March 2000, appointed by Bill Clinton.
  Fact 1.35: Jay W. Johnson held the office from May 2000 to August 2001.
  Fact 1.36: Henrietta H. Fore held the office from August 2001 to August 2005, appointed by George W. Bush.
  Fact 1.37: Edmund C. Moy held the office from September 2006 to January 2011.
  Fact 1.38: David J. Ryder has held the office since April 2018, appointed by Donald Trump.

Retrieved items:
<item 1>
United States two-dollar bill
In 1891 the reverse of the Series of 1890 Treasury Note was redesigned because the treasury felt that it was too `` busy '' which would make it too easy to
counterfeit . More open space was incorporated into the new design . In 1896 , the `` Educational Series '' Silver Certificate was issued . The entire obverse
of the note was covered in artwork with an allegorical figure of science presenting steam and electricity to commerce and manufacture . The reverse of the note
featured portraits of Robert Fulton and Samuel F.B. Morse surrounded by an ornate design that occupied almost the entire note . By 1899 , however , The $2
Silver Certificate was redesigned with a small portrait of George Washington surrounded by allegorical figures representing agriculture and mechanics . Robert
Fulton and Samuel Morse depicted on the reverse of the 1896 $2 ' Educational Series '' Silver Certificate . The final design of the United States ' silver
certificate series featuring George Washington , printed in 1899 . The only large - sized , Federal Reserve Note - like $2 bill was issued in 1918 as a Federal
Reserve Bank Note .
</item 1>

<item 2>
Gerald Ford
August 14 , 2009 . Retrieved September 7 , 2011 . Jump up ^ United States Secret Service . `` Public Report of the White House Security Review '' . United
States Department of the Treasury . Retrieved January 3 , 2007 . Jump up ^ Lee , Vic ( January 2 , 2007 ) . `` Interview : Woman Who Tried To Assassinate Ford
'' . San Francisco : KGO - TV . Retrieved January 3 , 2007 . Jump up ^ `` John Paul Stevens '' . Oyez . Archived from the original on August 22 , 2006 .
Retrieved December 31 , 2006 . Jump up ^ `` News Release , Congressman Gerald R. Ford '' ( PDF ) . The Gerald R. Ford Presidential Library . April 15 , 1970 .
Retrieved November 18 , 2010 . Jump up ^ Levenick , Christopher ( September 25 , 2005 ) . `` The Conservative Persuasion '' . The Daily Standard . Retrieved
December 31 , 2006 .
</item 2>

<item 3>
Battles of Saratoga
President '' Cabinet of the United States Secretary of State Attorney General Secretary of the Treasury Secretary of War Judiciary Act of 1789 Nonintercourse
Act Whiskey Rebellion Militia Acts of 1792 Coinage Act of 1792 United States Mint Proclamation of Neutrality Neutrality Act of 1794 Jay Treaty Pinckney 's
Treaty Slave Trade Act of 1794 Residence Act Thanksgiving Proclamation Farewell Address State of the Union Address 1790 1791 1792 1793 1796 Cabinet Federal
judicial appointments Views and public image Presidential library The Washington Papers Religious views Washington and slavery Town Destroyer Legacy Life and
homes Early life Birthplace Ferry Farm boyhood home Mount Vernon Gristmill Woodlawn Plantation Samuel Osgood House , First Presidential Mansion Alexander Macomb
House , Second Presidential Mansion President 's House , Philadelphia Germantown White House Custis estate Potomac Company James River and Kanawha Canal
Mountain Road Lottery Congressional Gold Medal Thanks of Congress President - General of the Society of the Cincinnati Washington College Washington and Lee
University Electoral history of George Washington Memorials and depictions Washington , D.C.
</item 3>

<item 4>
United States two-dollar bill
Federal Reserve Bank of Minneapolis . Retrieved January 2 , 2018 . Jump up ^ Stone , Suzanne J. ( March -- April 1976 ) . `` The $2 Bill Returns '' ( PDF ) .
The Economic Review . Federal Reserve Bank of Richmond . 62 ( 2 ) . Retrieved December 21 , 2014 . Jump up ^ `` $2.00 still printed ? '' . Ustreas.gov .
Archived from the original on July 25 , 2010 . Retrieved July 27 , 2010 . Jump up ^ `` $2 accepting vending machines '' . 4mega-vending.com . Retrieved February
9 , 2011 . Jump up ^ `` Use The $2 '' . Retrieved October 30 , 2008 . ^ Jump up to : `` Series 2003A $2 '' . USpapermoney.info . Retrieved February 9 , 2011 .
Jump up ^ `` FAQs : Denominations of currency '' . United States Department of the Treasury . Archived from the original on August 25 , 2014 .
</item 4>

<item 5>
Director of the United States Mint
Hayes James P. Kimball July 1885 October 1889 Grover Cleveland Edward O. Leech October 1889 May 1893 Benjamin Harrison Robert E. Preston November 1893 February
1898 Grover Cleveland George E. Roberts February 1898 July 1907 William McKinley Frank A. Leach September 1907 August 1909 Theodore Roosevelt A. Piatt Andrew
November 1909 June 1910 William Howard Taft George E. Roberts July 1910 November 1914 Robert W. Woolley March 1915 July 1916 Woodrow Wilson F.H.
</item 5>

<item 6>
Large denominations of United States currency
currency were issued in high - denomination notes across nearly 20 different series dates . The obverse of United States banknotes generally depict either
historical figures , allegorical figures symbolizing significant concepts ( e.g. , liberty , justice ) , or a combination of both . The reverse designs range
from abstract scroll - work with ornate denomination identifiers to reproductions of historical art works . Public versus institutional use ( edit ) Series 1934
gold certificates ( $100 , $1,000 , $10,000 and $100,000 ) were issued after the gold standard was repealed and gold was compulsorily confiscated by order of
President Franklin Roosevelt on March 9 , 1933 ( see United States Executive Order 6102 ) . Thus the series 1934 notes were used only for intragovernmental (
i.e. , Federal Reserve Bank ) transactions and were not issued to the public . This series was discontinued in 1940 . The series 1928 gold certificate reverse
was printed in black and green . See history of the United States dollar .
</item 6>

<item 7>
Director of the United States Mint
Bush Philip N. Diehl June 1994 March 2000 Bill Clinton Jay W. Johnson May 2000 August 2001 Henrietta H. Fore August 2001 August 2005 George W. Bush Edmund C.
Moy September 2006 January 2011 David J. Ryder April 2018 Incumbent Donald Trump References ( edit ) Jump up ^ About the Mint at usmint.gov ( retrieved 20 April
2015 ) . Jump up ^ Gilkes , Paul ( 23 January 2017 ) . `` Rhett Jeppson leaves U.S. Mint as principal deputy director '' . coinworld.com . Retrieved 13 April
2017 . Jump up ^ `` Director 's Office '' . US Mint . Retrieved 13 April 2017 .
</item 7>

<item 8>
United States two-dollar bill
dollar U.S. Mint Philadelphia San Francisco Denver West Point Bureau of Engraving and Printing Mutilated currency Current coinage Penny ( 1 ¢ ) Nickel ( 5 ¢ )
Dime ( 10 ¢ ) Quarter ( 25 ¢ ) Half dollar ( 50 ¢ ) Dollar ( $1 ) Bullion coinage America the Beautiful Silver Bullion Coins American Buffalo American Gold
Eagle American Platinum Eagle American Silver Eagle American Palladium Eagle Current paper money $1 $2 $5 $10 $20 $50 $100 See also Bicentennial coinage
Commemoratives Early Commemoratives Modern Commemoratives Confederate dollar Large denominations Obsolete denominations Promotional fake denominations
Counterfeit United States currency Mill Coin production In God We Trust E pluribus unum Annuit cœptis Nicknames Replacement banknote Sales tax token Retrieved
from `` https://en.wikipedia.org/w/index.
</item 8>

<item 9>
Vice President of the United States
Vice president of the United States - wikipedia Vice president of the United States Jump to : navigation , search For a list of office - holders , see List of
Vice Presidents of the United States . Vice President of the United States of America Vice Presidential seal Vice Presidential standard Incumbent Mike Pence
since January 20 , 2017 Executive branch of the U.S. government Office of the Vice President Style Mr. Vice President ( Informal ) The Honorable ( Formal ) Mr.
President ( When presiding over Senate ) His Excellency ( In international correspondence ) Member of Cabinet National Security Council President of the U.S.
Senate Residence Number One Observatory Circle Seat Washington , D.C. Appointer Electoral College Term length 4 years Constituting instrument U.S.
</item 9>

<item 10>
Director of the United States Mint
US Mint . Retrieved 13 April 2017 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Director_of_the_United_States_Mint&oldid=836791366 ''
Categories : Directors of the United States Mint United States Department of the Treasury 1792 establishments in the United States Talk About Wikipedia Add
links This page was last edited on 16 April 2018 , at 21 : 26 . About Wikipedia
</item 10>

<item 11>
Large denominations of United States currency
dollar U.S. Mint Philadelphia San Francisco Denver West Point Bureau of Engraving and Printing Mutilated currency Current coinage Penny ( 1 ¢ ) Nickel ( 5 ¢ )
Dime ( 10 ¢ ) Quarter ( 25 ¢ ) Half dollar ( 50 ¢ ) Dollar ( $1 ) Bullion coinage America the Beautiful Silver Bullion Coins American Buffalo American Gold
Eagle American Platinum Eagle American Silver Eagle American Palladium Eagle Current paper money $1 $2 $5 $10 $20 $50 $100 See also Bicentennial coinage
Commemoratives Early Commemoratives Modern Commemoratives Confederate dollar Large denominations Obsolete denominations Promotional fake denominations
Counterfeit United States currency Mill Coin production In God We Trust E pluribus unum Annuit cœptis Nicknames Replacement banknote Sales tax token ( hide )
Obsolete United States currency and coinage Topics United States coinage United States dollar History of the United States dollar Coins Half cent ( 1793 -- 1857
) Fugio Cent ( 1787 ) Large cent ( 1793 -- 1857 ;
</item 11>

<item 12>
Director of the United States Mint
Director of the United States Mint - wikipedia Director of the United States Mint Jump to : navigation , search Seal of the United States Mint . The Director of
the United States Mint is the head of the United States Mint . The position is currently vacant . Since January 20 , 2017 , the senior career official at the
Mint has been Acting Principal Deputy Director David Motl . The office of Director has existed since the creation of the Mint by the Coinage Act of 1792 .
Initially appointed serving at the pleasure of the President of the United States , the Coinage Act of 1873 specified a five - year term for Directors . The
Director operates with general directions provided by the United States Secretary of the Treasury . Since the resignation of Edmund C. Moy in 2011 the mint has
been without an official director . Initially Matthew Rhett Jeppson was nominated by US President Barack Obama to become the mint 's 39th director and was given
the temporary title of principal deputy director , however the nomination was never confirmed by the Senate . Jeppson stepped down as principal deputy director
in January 2017 , being replaced by Acting Principal Deputy Director David Motl .
</item 12>

<item 13>
United States two-dollar bill
( 1997 documentary series ) Liberty 's Kids ( 2002 animated series ) John Adams ( 2008 miniseries ) Jefferson 's Garden ( 2015 play ) Hamilton ( 2015 musical )
Jefferson -- Eppes Trophy Wine bottles controversy Family Peter Jefferson ( father ) Jane Randolph Jefferson ( mother ) Lucy Jefferson Lewis ( sister ) Randolph
Jefferson ( brother ) Isham Randolph ( grandfather ) William Randolph ( great - grandfather ) Martha Jefferson ( wife ) Martha Jefferson Randolph ( daughter )
Mary Jefferson Eppes ( daughter ) Harriet Hemings ( daughter ) Madison Hemings ( son ) Eston Hemings ( son ) Thomas J. Randolph ( grandson ) Francis Eppes (
grandson ) George W. Randolph ( grandson ) John Wayles Jefferson ( grandson ) Thomas Mann Randolph Jr. ( son - in - law ) John Wayles Eppes ( son - in - law )
John Wayles ( father - in - law ) Dabney Carr ( brother - in - law ) Dabney Carr ( nephew ) ← John Adams James Madison → ( hide ) United States currency and
coinage Topics Federal Reserve System Federal Reserve Note U.S. dollar U.S.
</item 13>

<item 14>
United States two-dollar bill
National Bank Notes were issued in 1875 and feature a woman unfurling a flag and a big 2 ( Lazy Duce ) on the obverse , the reverse has the king of England
smoking tobacco and an eagle with a shield . The second two - dollar denomination in the silver certificate series printed in 1891 . This note features United
States Secretary of the Treasury William Windom . In 1886 , the first $2 silver certificate with a portrait of United States Civil War General Winfield Scott
Hancock on the left of the obverse was issued . This design went on until 1891 when a new $2 Silver Certificate was issued with a portrait of U.S. Treasury
Secretary William Windom in the center of the obverse . Two - dollar Treasury , or `` Coin '' , Notes were first issued for government purchases of silver
bullion in 1890 from the silver mining industry . The reverse featured large wording of TWO in the center and a numeral 2 to the right surrounded by an ornate
design that occupied almost the entire note .
</item 14>

<item 15>
Little Rock Nine
In 2007 , the United States Mint made available a commemorative silver dollar to `` recognize and pay tribute to the strength , the determination and the
courage displayed by African - American high school students in the fall of 1957 . '' The obverse depicts students accompanied by a soldier , with nine stars
symbolizing the Little Rock Nine . The reverse depicts an image of Little Rock Central High School , c. 1957 . Proceeds from the coin sales are to be used to
improve the National Historic Site . On December 9 , 2008 , the Little Rock Nine were invited to attend the inauguration of President - elect Barack Obama , the
first African - American to be elected President of the United States . On February 9 , 2010 , Marquette University honored the group by presenting them with
the Père Marquette Discovery Award , the university 's highest honor , one that had previously been given to Mother Teresa , Archbishop Desmond Tutu , Karl
Rahner , and the Apollo 11 astronauts , among other notables .
</item 15>

<item 16>
United States two-dollar bill
Small size ( edit ) The first small - size $2 Legal Tender Note printed ( Smithsonian ) Type Series Treasurer Secretary Seal Legal Tender Note 1928 , 1928 - A
to G Tate , Woods , Julian , Clark Mellon , Mills , Morgenthau , Vinson , Snyder Red Legal Tender Note 1953 , 1953 - A to C Priest , Smith , Granahan Humphrey ,
Anderson , Dillon Red Legal Tender Note 1963 , 1963 - A Kathryn E. Granahan Dillon & Fowler Red Federal Reserve Note 1976 Francine I. Neff William E. Simon
Green Federal Reserve Note 1995 Mary Ellen Withrow Robert E. Rubin Green Federal Reserve Note 2003 Rosario Marin John W. Snow Green Federal Reserve Note 2003 -
A Anna Escobedo Cabral John W. Snow Green Federal Reserve Note 2009 Rosa Gumataotao Rios Timothy F. Geithner Green Federal Reserve Note 2013 Rosa Gumataotao
Rios Jack Lew Green ^ α These are sourced by The Official Red Book ( Whitman ) . Visual snapshot ( edit ) A chronological display of the American two - dollar
bill .
</item 16>

<item 17>
Large denominations of United States currency
379c Meade - George George Meade ( Charles Burt ) 2 known ( variety ) 3 known ( type ) 001000 $1,000 NBN 1865 -- 75 Fr. 465 Proof zScott - Winfield - Washington
- George Scott entering City of Mexico ( left ) ( Alfred Jones ) United States Capitol ( right ) ( James Smillie ) Washington resigning his commission ( rev ) (
Frederick Girsch ) Unknown 001000 $1,000 FRN 1918 Fr. 1133d Hamilton - Alexander Alexander Hamilton ( G.F.C. Smillie ) Eagle ( rev ) ( Marcus W. Baldwin )
001000 $1,000 GC 1863 Fr. 1166e Proof zEagle - shield - Justice - scales Eagle with shield or E Pluribus Unum ( Charles Skinner ) Justice with scales Unique
001000 $1,000 GC 1870 -- 75 Fr. 1166o Proof Hamilton - Alexander Alexander Hamilton ( Charles Burt ) Unique 001000 $1,000 GC 1882 Fr. 1218g Hamilton - Alexander
Alexander Hamilton ( G.F.C.
</item 17>

<item 18>
Vice President of the United States
Senate vice presidential bust collection In fiction Presidents actors Vice Presidents actors Candidates Line of succession U.S. Government Portal Biography
Portal Presidents of the United States Presidential line of succession in the United States of America Vice President ( Mike Pence ) Speaker of the House of
Representatives ( Paul Ryan ) President pro tempore of the Senate ( Orrin Hatch ) Secretary of State ( Mike Pompeo ) Secretary of the Treasury ( Steven Mnuchin
) Secretary of Defense ( Jim Mattis ) Attorney General ( Jeff Sessions ) Secretary of the Interior ( Ryan Zinke ) Secretary of Agriculture ( Sonny Perdue )
Secretary of Commerce ( Wilbur Ross ) Secretary of Labor ( Alex Acosta ) Secretary of Health and Human Services ( Alex Azar ) Secretary of Housing and Urban
Development ( Ben Carson ) Secretary of Transportation ( Elaine Chao ) Secretary of Energy ( Rick Perry ) Secretary of Education ( Betsy DeVos ) Secretary of
Veterans Affairs ( Robert Wilkie ) Secretary of Homeland Security ( Kirstjen Nielsen ) Jump up ^ Although Elaine Chao is the current Secretary of Transportation
, she is not a natural - born citizen ( acquired U.S. citizenship by naturalization ) and thus ineligible for the presidency .
</item 18>

<item 19>
Director of the United States Mint
List of Directors of the United States Mint ( edit ) Name Assumed Office Left Office President Appointed By David Rittenhouse April 1792 June 1795 George
Washington Henry William de Saussure July 1795 October 1795 Elias Boudinot October 1795 July 1805 Robert Patterson January 1806 July 1824 Thomas Jefferson
Samuel Moore July 1824 July 1835 James Monroe Robert M. Patterson May 1835 July 1851 Andrew Jackson George Nicholas Eckert July 1851 April 1853 Millard Fillmore
Thomas M. Pettit April 1853 May 1853 Franklin Pierce James Ross Snowden June 1853 May 1861 James Pollock May 1861 September 1866 Abraham Lincoln William
Millward October 1866 April 1867 Andrew Johnson Henry Linderman April 1867 May 1869 James Pollock May 1869 March 1873 Ulysses S. Grant Henry Linderman April
1873 December 1878 Horatio C. Burchard February 1879 June 1885 Rutherford B. Hayes James P. Kimball July 1885 October 1889 Grover Cleveland Edward O.
</item 19>

<item 20>
Director of the United States Mint
Woolley March 1915 July 1916 Woodrow Wilson F.H. von Engelken September 1916 March 1917 Raymond T. Baker March 1917 March 1922 Frank Edgar Scobey March 1922
September 1923 Warren G. Harding Robert J. Grant November 1923 May 1933 Calvin Coolidge Nellie Tayloe Ross May 1933 April 1953 Franklin D. Roosevelt William H.
Brett July 1954 January 1961 Dwight D. Eisenhower Eva Adams October 1961 August 1969 John F. Kennedy Mary Brooks September 1969 February 1977 Richard Nixon
Stella Hackel Sims November 1977 April 1981 Jimmy Carter Donna Pope July 1981 August 1991 Ronald Reagan David J. Ryder September 1992 November 1993 George H.W.
</item 20>
=== END ITEM id=e7c85f96cd153343 ===

=== ITEM id=8323dc68b71f94f5 ===
Gold sentences and facts:
Sentence 0: Midland F1 Racing (also known as MF1 Racing) was a Formula One constructor and racing team.
  Fact 0.0: Midland F1 Racing was a Formula One constructor.
  Fact 0.1: Midland F1 Racing was a racing team.
  Fact 0.2: Midland F1 Racing is also known as MF1 Racing.
Sentence 1:  In 2007, the team competed as Spyker F1, and in 2008 was sold to Indian businessman Vijay Mallya and was renamed Force India F1.
  Fact 1.0: In 2007, the team competed as Spyker F1.
  Fact 1.1: In 2008, the team was sold to Indian businessman Vijay Mallya.
  Fact 1.2: In 2008, the team was renamed Force India F1.
Sentence 2: The Spyker F1 Team, known as the Etihad Aldar Spyker F1 Team for sponsorship reasons was a Formula One team that competed in the 2007 Formula One World Championship, and was created by Spyker Cars after their buyout of the short-lived Midland F1 (formerly Jordan Grand Prix) team.
  Fact 2.0: The Spyker F1 Team was known as the Etihad Aldar Spyker F1 Team for sponsorship reasons.
  Fact 2.1: The Spyker F1 Team was a Formula One team.
  Fact 2.2: The Spyker F1 Team competed in the 2007 Formula One World Championship.
  Fact 2.3: The Spyker F1 Team was created by Spyker Cars after their buyout of the short-lived Midland F1 team.
  Fact 2.4: Midland F1 was formerly known as Jordan Grand Prix.

Retrieved items:
<item 1>
Eddie Irvine
Edmund Irvine Jr. (born 10 November 1965) is a retired British racing driver from Northern Ireland.

 He was a Formula One driver between 1993 and 2002, and runner-up in the 1999 World Drivers' Championship, driving for Scuderia Ferrari.
</item 1>

<item 2>
2013–14 Midlands football leagues (levels 9–10)
The 2013–14 Midland Football Alliance season was the 20th and final in the history of Midland Football Alliance, a football competition in England.

 The 2013–14 Midland Football Combination season (known as the 2013–14 Athium Midland Football Combination for sponsorship reasons) was the 77th and final in
the history of Midland Football Combination and it was a feeder to the Midland Football Alliance.

 The 2013–14 West Midlands (Regional) League season was the 114th in the history of the West Midlands (Regional) League.

 It was also a feeder league to the Midland Football Alliance.

 At the end of the season the Midland Alliance and the Midland Combination merged to form the Midland Football League.
</item 2>

<item 3>
1997 Argentine Grand Prix
The 1997 Argentine Grand Prix was a Formula One motor race held at Autódromo Oscar Alfredo Gálvez in Buenos Aires, Argentina on 13 April 1997.

 It was the third race of the 1997 Formula One season and the 600th World Championship event.

 The 72-lap race was won by Williams driver Jacques Villeneuve after he started from pole position.

 Eddie Irvine finished second for the Ferrari team and Jordan driver Ralf Schumacher came in third.
</item 3>

<item 4>
1997 Japanese Grand Prix
The 1997 Japanese Grand Prix (officially known as the XXIII Fuji Television Japanese Grand Prix) was a Formula One motor race held on 12 October 1997 at the
Suzuka Circuit, Suzuka.

 It was the 16th and penultimate race of the 1997 Formula One season.

 The 53-lap race was won by Michael Schumacher for the Ferrari team after starting from second position.

 Heinz-Harald Frentzen finished second in a Williams, and Eddie Irvine third in the other Ferrari.

 Irvine led much of the race before moving over to assist Schumacher's championship battle by blocking Drivers' Championship leader Jacques Villeneuve.
</item 4>

<item 5>
1999 Japanese Grand Prix
The 1999 Japanese Grand Prix (formally the XXV Fuji Television Japanese Grand Prix) was a Formula One motor race held on 31 October 1999 at the Suzuka
International Racing Course in Suzuka, Japan.

 It was the sixteenth and final round of the 1999 Formula One season.

 The 53-lap race was won by McLaren driver Mika Häkkinen after starting from second position.

 Michael Schumacher finished second in a Ferrari with team-mate Eddie Irvine finishing third.

 Häkkinen's victory confirmed him as 1999 Drivers' Champion.

 Ferrari were also confirmed as Constructors' Champions.
</item 5>

<item 6>
Jordan 194
The Jordan 194 was a Formula One car for the 1994 season.

 The number 14 seat was taken by Rubens Barrichello and the number 15 seat was taken by Eddie Irvine.

 Kelvin Burt was named as test driver, but his mileage in the car was limited.

 The engine was a Hart 1035 3.5 V10, a developed version of the engine which had proved promising in 1993.

 The team's main sponsor was Sasol, with additional financial support coming from Arisco, the Irish government and other smaller sponsors.

 With driver aids such as traction control and active suspension banned for the 1994 season, the car used a conventional semi-automatic gearbox and pushrod
double wishbone suspension.

 The simpler technical regulations of 1994 seemed to benefit Jordan and the 194 recaptured the level of performance seen in the team's debut season, 1991.

 Indeed, the cut-down airbox and drooping front wing of the 194 recalled the design features of the 1991 car.
</item 6>

<item 7>
2005 Chinese Grand Prix
The 2005 Chinese Grand Prix was the final Formula One motor race of the 2005 Formula One season which took place on 16 October 2005 at the Shanghai
International Circuit.

 This was the second Chinese Grand Prix to be held since the event's 2004 inception.

 The race was won by the new World Champion, Renault's Fernando Alonso.

 McLaren driver Kimi Räikkönen was four seconds behind in second position, a reflection of their season long duel for the championship.

 Toyota driver Ralf Schumacher was third.

 Renault won the Constructors' Championship at this race; they had led McLaren by two points before the start of the race.

 This was the final race for Antônio Pizzonia, the Minardi and Jordan teams, although both teams continued into 2006 under different names (Scuderia Toro Rosso
and Midland F1 Racing respectively).

 This was also last win for a car equipped with a 6-speed gearbox and with a V10 engine.
</item 7>

<item 8>
Jaguar R3
The Jaguar R3 is a Formula One racing car with which Jaguar Racing competed in the 2002 Formula One season.

 The car was launched on January 4, 2002.

 It was driven by Eddie Irvine and Pedro de la Rosa, both retained from 2001.
</item 8>

<item 9>
Spyker F1
The Spyker F1 Team, known as the Etihad Aldar Spyker F1 Team for sponsorship reasons was a Formula One team that competed in the 2007 Formula One World
Championship, and was created by Spyker Cars after their buyout of the short-lived Midland F1 (formerly Jordan Grand Prix) team.

 The change to the Spyker name was accompanied by a switch in racing livery from the red and white previously used by Midland, to an orange and silver
scheme—already seen on the Spyker Spyder GT2-R—orange being the national colour and the auto racing colour of the Netherlands.

 At the end of the 2007 season the team was sold and renamed Force India.
</item 9>

<item 10>
Midland F1 Racing
Midland F1 Racing (also known as MF1 Racing) was a Formula One constructor and racing team.

 It competed in the 2006 Formula One season with drivers Christijan Albers and Tiago Monteiro.

 The team was created by the renaming of Jordan Grand Prix after its purchase by Canadian businessman, and owner of the Midland Group, Alex Shnaider.

 The team was registered as the first Russian Formula One team, reflecting Shnaider's roots, although it continued to be based in the United Kingdom, at
Jordan's Silverstone factory.

 Towards the end of the 2006 season, the team was sold to Spyker Cars N.V.; the team raced in its last three Grands Prix under the official name "Spyker MF1
Racing".

 In 2007, the team competed as Spyker F1, and in 2008 was sold to Indian businessman Vijay Mallya and was renamed Force India F1.
</item 10>

<item 11>
F1 2000 (video game)
F1 2000 is a racing video game based on the 2000 Formula One season, developed by EA Sports and released for the PlayStation and Microsoft Windows formats.

 "F1 2000" was the last Visual Sciences F1 racing game to appear on the "PlayStation".

 With an official FIA Formula One license, it includes the full 2000 world championship season, including the new Indianapolis circuit and the Jaguar Racing
team.

 A rival game, "F1 Championship Season 2000", was released on December 23, 2000 for PC, PlayStation, PlayStation 2, Macintosh and Game Boy Color.
</item 11>

<item 12>
Marussia F1
The Marussia F1 Team (subsequently Manor Marussia F1 Team) was an Anglo-Russian Formula One racing team and constructor which was based in Banbury, Oxfordshire
in the United Kingdom.

 The team was operated by Manor Motorsport (formerly Marussia Manor Racing), which was previously a subsidiary of Marussia Motors, a now defunct sports car
manufacturer which was based in Moscow.

 The team originally started racing in under the "Virgin Racing" name; the following year Virgin adopted Marussia as a title sponsor becoming "Marussia Virgin
Racing" until being fully rebranded as the "Marussia F1 Team" for .
</item 12>

<item 13>
Jordan 195
The Jordan 195 was a Formula One car for the 1995 season.

 The number 14 seat was taken by Rubens Barrichello and the number 15 seat was taken by Eddie Irvine.

 The team never employed a test driver.

 The engine was a Peugeot A10 3.0 V10.

 The team's main sponsor was Total.
</item 13>

<item 14>
1999 British Grand Prix
The 1999 British Grand Prix was a Formula One motor race held on 11 July 1999 at the Silverstone Circuit near Silverstone, England.

 It was the eighth race of the 1999 Formula One season.

 The 60-lap race was won by McLaren driver David Coulthard after he started from third position.

 Eddie Irvine finished second for the Ferrari team and Williams driver Ralf Schumacher came in third.
</item 14>

<item 15>
Simtek
Simtek (Simulation Technology) was an engineering consultancy firm and Formula One racing team.

 The Formula One (F1) engineering consultancy arm, Simtek Research, was founded in 1989 by Max Mosley and Nick Wirth.

 It originally was involved in many areas of Formula One, including wind tunnel construction and chassis building for third parties.

 Simtek Grand Prix, the racing team, launched in 1993 and competed in the 1994 and 1995 seasons achieving a best result of ninth place.

 With large debts and a lack of sponsorship money, Simtek went into voluntary liquidation in June 1995.
</item 15>

<item 16>
Speedway Motorsports
Speedway Motorsports, Inc. (SMI) is an American corporation that owns and manages racing facilities that host NASCAR, IndyCar Series, NHRA, World of Outlaws and
other motor racing series.

 The company's headquarters are located at Charlotte Motor Speedway, in the suburbs of Charlotte, NC.

 SMI owns nine racing facilities with a combined seating capacity of approximately 885,000.

 In addition to operating racetracks, SMI owns Performance Racing Network (PRN), U.S. Legends Cars International, and co-owns Motorsports Authentics.
</item 16>

<item 17>
2012–13 Midlands football leagues (levels 9–10)
The 2012–13 Midland Football Alliance season is the 19th in the history of Midland Football Alliance a football competition in England.

 The 2012–13 Midland Football Combination season (known as the 2012–13 Athium Midland Football Combination for sponsorship reasons) is the 76th in the history
of Midland Football Combination a football competition in England and feeder to the Midland Football Alliance.

 The 2012–13 West Midlands (Regional) League season is the 113th in the history of the West Midlands (Regional) League.

 It is also a feeder league to the Midland Football Alliance.
</item 17>

<item 18>
2001 Monaco Grand Prix
The 2001 Monaco Grand Prix (formally the LIX Grand Prix de Monaco) was a Formula One motor race held at the Circuit de Monaco on 27 May 2001.

 It was the seventh race of the 2001 Formula One season.

 The 78-lap race was won by Michael Schumacher driving for the Ferrari team.

 Rubens Barrichello finished second in the other Ferrari with Eddie Irvine third for the Jaguar team.

 Schumacher's win was his fourth of season, and Irvine's third place was the first podium position for the Jaguar team.
</item 18>

<item 19>
Jaguar R2
The Jaguar R2 was the car with which the Jaguar team competed in the Formula One season.

 It was driven by Eddie Irvine, who was in his second year with the team, and Luciano Burti, who had deputised for Irvine at the 2000 Austrian Grand Prix.

 However, the Brazilian was replaced by Pedro de la Rosa after only four Grands Prix.
</item 19>

<item 20>
Spyker F8-VII
The Spyker F8-VII (subsequently known as the Force India VJM01) was a Formula One car, constructed by Spyker F1 that competed in the 2007 Formula One World
Championship.

 A "B Specification" car named the Spyker F8-VIIB was launched at the Italian Grand Prix and used for the remainder of the 2007 season.

 The engine of Spyker F8-VII car was Ferrari 056 despite the team opted for 2006-spec engine due to cost reasons.

 For the 2008 World Championship, Force India used a slightly modified version of the F8-VIIB, called the Force India VJM01 named after team owners Vijay
Mallya, Jan Mol and Michiel Mol.

 The VJM01 used 2007-spec Ferrari 056 engines instead of 2008-spec.

 The F8-VII was the only car constructed by Spyker F1 in their own right after their take-over from the struggling Midland F1 team part way through 2006.
</item 20>
=== END ITEM id=8323dc68b71f94f5 ===

=== ITEM id=78877ddd90a2dc03 ===
Gold sentences and facts:
Sentence 0: Starting at 500 million Population ( in billions ) 0.5 8 Year 1500 1804 1927 2024 Years elapsed 304 123 47 50
  Fact 0.0: The starting value is 500 million.
  Fact 0.1: The population values, in billions, are 0.5 and 8.
  Fact 0.2: The year values are 1500, 1804, 1927 and 2024.
  Fact 0.3: The years elapsed values are 304, 123, 47 and 50.

Retrieved items:
<item 1>
World population
October 12 , 1999 . Retrieved August 1 , 2010 . Jump up ^ `` Population Growth over Human History '' . University of Michigan . January 4 , 2006 . Archived from
the original on July 24 , 2011 . Retrieved March 9 , 2013 . ^ Jump up to : Figures include the former Soviet countries in Europe . Caselli , Graziella ;
Gillaume Wunsch ; Jacques Vallin ( December 20 , 2005 ) . Demography : Analysis and Synthesis , Four Volume Set : A Treatise in Population . Academic Press . p.
42 . ISBN 978 - 0 - 12 - 765660 - 1 . ^ Jump up to : `` UN report -- 2004 data '' ( PDF ) . Archived from the original ( PDF ) on February 5 , 2016 . Retrieved
August 1 , 2010 . Jump up ^ `` World Population Prospects The 2015 Revision '' ( PDF ) . Jump up ^ `` The World at Six Billion '' . UN Population Division .
</item 1>

<item 2>
Graph query row:
entity: World population
relationship: RELATED_TO
milestone: World population reached one billion
date: 1804
</item 2>

<item 3>
World population
000 BC < 0.015 0 0 10,000 BC 8000 BC 5 6500 BC 5 5000 BC 5 4000 BC 7 3000 BC 14 2000 BC 27 1000 BC 50 7 33 9 500 BC 100 14 66 16 AD 1 200 23 141 28 1000 400 70
269 50 8 1500 458 86 243 84 39 1600 580 114 339 111 10 1700 682 106 436 125 10 1750 791 106 502 163 16 1800 1,000 107 656 203 24 7 1850 1,262 111 809 276 38 26
1900 1,650 133 947 408 74 82 6 1950 2,525 229 1,394 549 169 172 12.7 1955 2,758 254 1,534 577 193 187 14.
</item 3>

<item 4>
World population
The vertical axis is logarithmic and is in millions of people . Population size fluctuates at differing rates in differing regions . Nonetheless , population
growth is the long - standing trend on all inhabited continents , as well as in most individual states . During the 20th century , the global population saw its
greatest increase in known history , rising from about 1.6 billion in 1900 to over 6 billion in 2000 . A number of factors contributed to this increase ,
including the lessening of the mortality rate in many countries by improved sanitation and medical advances , and a massive increase in agricultural
productivity attributed to the Green Revolution . In 2000 , the United Nations estimated that the world 's population was growing at an annual rate of 1.14 % (
equivalent to around 75 million people ) , down from a peak of 88 million per year in 1989 . By 2000 , there were approximately ten times as many people on
Earth as there had been in 1700 .
</item 4>

<item 5>
World population
758 254 1,534 577 193 187 14.2 1960 3,018 285 1,687 606 221 204 15.8 1965 3,322 322 1,875 635 254 219 17.5 1970 3,682 366 2,120 657 288 231 19.7 4,061 416 2,378
677 326 242 21.5 1980 4,440 478 2,626 694 365 254 23.0 1985 4,853 550 2,897 708 406 267 24.9 5,310 632 3,202 721 447 281 27.0 1995 5,735 720 3,475 728 487 296
29.1 2000 6,127 814 3,714 726 527 314 31.1 2005 6,520 920 3,945 729 564 329 33.4 6,930 1,044 4,
</item 5>

<item 6>
World population
Archived from the original on May 11 , 2009 . Retrieved 2013 - 07 - 26 . Jump up ^ Lutz , Wolfgang ; Sanderson , Warren ; Scherbov , Sergei ( 1997 - 06 - 19 ) .
`` Doubling of world population unlikely '' . Nature . 387 ( 6635 ) : 803 -- 805 . doi : 10.1038 / 42935 . PMID 9194559 . Retrieved 2012 - 10 - 23 . ^ Jump up
to : `` World faces ' perfect storm ' of problems by 2030 , chief scientist to warn '' . The Guardian . March 18 , 2009 . Retrieved February 18 , 2013 . Jump up
^ Jowit , Juliette ( October 23 , 2011 ) . `` Paul Ehrlich , a prophet of global population doom who is gloomier than ever '' . The Guardian . London .
Retrieved July 22 , 2013 .
</item 6>

<item 7>
World population
Jump up ^ Carrington , Damien ( September 18 , 2014 ) . `` World population to hit 12bn in 2100 -- with 70 % chance of continuous rise '' . The Guardian .
Retrieved September 21 , 2014 . Jump up ^ Gerland , P. ; Raftery , A.E. ; Ev Ikova , H. ; Li , N. ; Gu , D. ; Spoorenberg , T. ; Alkema , L. ; Fosdick , B.K. ;
Chunn , J. ; Lalic , N. ; Bay , G. ; Buettner , T. ; Heilig , G.K. ; Wilmoth , J. ( September 14 , 2014 ) . `` World population stabilization unlikely this
century '' . Science . AAAS. 346 ( 6206 ) : 234 -- 7 . Bibcode : 2014Sci ... 346 ... 234G . doi : 10.1126 / science. 1257469 . ISSN 1095 - 9203 . PMC 4230924 .
</item 7>

<item 8>
World population
The population of the Indian subcontinent , which was about 125 million in 1750 , increased to 389 million in 1941 ; today , India , Pakistan and Bangladesh are
collectively home to about 1.63 billion people . Java had about 5 million inhabitants in 1815 ; its present - day successor , Indonesia , now has a population
of over 140 million . In just one hundred years , the population of Brazil decupled ( x10 ) , from about 17 million in 1900 , or about 1 % of the world
population in that year , to about 176 million in 2000 , or almost 3 % of the global population in the very early 21st century . Mexico 's population grew from
13.6 million in 1900 to about 112 million in 2010 . Between the 1920s and 2000s , Kenya 's population grew from 2.9 million to 37 million .
</item 8>

<item 9>
World population
Early estimates for the population of the world date to the 17th century : William Petty in 1682 estimated world population at 320 million ( modern estimates
ranging close to twice this number ) ; by the late 18th century , estimates ranged close to one billion ( consistent with modern estimates ) . More refined
estimates , broken down by continents , were published in the first half of the 19th century , at 600 to 1000 million in the early 1800s and at 800 to 1000
million in the 1840s . Antiquity and Middle ages ( edit ) Main articles : Classical demography and Medieval demography Estimates of the population of the world
at the time agriculture emerged in around 10,000 BC have ranged between 1 million and 15 million . Even earlier , genetic evidence suggests humans may have gone
through a population bottleneck of between 1,000 and 10,000 people about 70,000 BC , according to the Toba catastrophe theory . By contrast , it is estimated
that around 50 -- 60 million people lived in the combined eastern and western Roman Empire in the 4th century AD .
</item 9>

<item 10>
World population
Jump up ^ `` 2006 report highlights '' ( PDF ) . United Nations . Retrieved August 1 , 2010 . Jump up ^ `` UN population estimates and projections , database
query , August 2009 '' . United Nations . March 11 , 2009 . Retrieved August 1 , 2010 . Jump up ^ Randers , Jorgen ( 2012 ) . 2052 : A Global Forecast for the
Next Forty Years . Vermont : Chelsea Green Publishing . p. 62 . Jump up ^ World population to keep growing this century , hit 11 billion by 2100 . UWToday .
September 18 , 2014 ^ Jump up to : `` World Population Prospects : The 2008 Revision '' ( PDF ) . Population Division of the Department of Economic and Social
Affairs of the United Nations Secretariat . June 2009 . Retrieved June 20 , 2013 . Jump up ^ `` The World at Six Billion '' . United Nations . October 12 , 1999
. Retrieved August 1 , 2010 .
</item 10>

<item 11>
Graph query row:
entity: World population
relationship: RELATED_TO
milestone: World population reached two billion
date: 1927
</item 11>

<item 12>
World population
Milestones by the billions ( edit ) Main article : World population milestones World population milestones in billions Population 5 6 7 8 9 Year 1804 1927 1960
1999 2011 2024 2042 Years elapsed -- -- 123 33 14 13 12 12 13 18 It is estimated that the world population reached one billion for the first time in 1804 . It
was another 123 years before it reached two billion in 1927 , but it took only 33 years to reach three billion in 1960 . Thereafter , the global population
reached four billion in 1974 , five billion in 1987 , six billion in 1999 and , according to the United States Census Bureau , seven billion in March 2012 . The
United Nations , however , estimated that the world population reached seven billion in October 2011 . According to current projections , the global population
will reach eight billion by 2024 , and will likely reach around nine billion by 2042 . Alternative scenarios for 2050 range from a low of 7.4 billion to a high
of more than 10.6 billion .
</item 12>

<item 13>
World population
The human population has been growing rapidly since the mid-1800s . In May 2008 , the price of grain was pushed up severely by the increased cultivation of
biofuels , the increase of world oil prices to over $140 per barrel ( $880 / m ) , global population growth , the effects of climate change , the loss of
agricultural land to residential and industrial development , and growing consumer demand in the population centres of China and India . Food riots subsequently
occurred in some countries . However , oil prices then fell sharply . Resource demands are expected to ease as population growth declines , but it is unclear
whether mass food wastage and rising living standards in developing countries will once again create resource shortages . David Pimentel , professor of ecology
and agriculture at Cornell University , estimates that the sustainable agricultural carrying capacity for the United States is about 200 million people ; its
population as of 2015 is over 300 million . In 2009 , the UK government 's chief scientific advisor , Professor John Beddington , warned that growing
populations , falling energy reserves and food shortages would create a `` perfect storm '' of shortages of food , water , and energy by 2030 .
</item 13>

<item 14>
World population
2 % ) 4,051 ( 37.6 % ) 644 ( 6.0 % ) 747 ( 6.9 % ) 510 ( 4.7 % ) 69 ( 0.6 % ) 2100 10,854 4,712 ( 43.4 % ) 4,185 ( 38.6 % ) 639 ( 5.9 % ) 736 ( 6.8 % ) 513 (
4.7 % ) 70 ( 0.6 % ) Mathematical approximations ( edit ) In 1975 , Sebastian von Hoerner proposed a formula for population growth which represented hyperbolic
growth with an infinite population in 2025 . The hyperbolic growth of the world population observed until the 1970s was later correlated to a non-linear second
order positive feedback between demographic growth and technological development .
</item 14>

<item 15>
World population
The transition from hyperbolic growth to slower rates of growth is related to the demographic transition . According to the Russian demographer Sergey Kapitsa ,
the world population grew between 67,000 BC and 1965 according to the following formula : N = C τ arccot ⁡ T 0 − T τ ( \ displaystyle N = ( \ frac ( C ) ( \ tau
) ) \ operatorname ( arccot ) ( \ frac ( T_ ( 0 ) - T ) ( \ tau ) ) ) where N is current population T is the current year C = ( 1.86 ± 0.01 ) 10 T = 2007 ± 1 τ
( \ displaystyle \ tau ) = 42 ± 1 Years for world population to double ( edit ) According to linear interpolation and extrapolation of UNDESA population
estimates , the world population has doubled , or will double , in the years listed in the tables below ( with two different starting points ) . During the 2nd
millennium , each doubling took roughly half as long as the previous doubling , fitting the hyperbolic growth model mentioned above .
</item 15>

<item 16>
World population
Projected figures vary depending on underlying statistical assumptions and the variables used in projection calculations , especially the fertility variable .
Long - range predictions to 2150 range from a population decline to 3.2 billion in the `` low scenario '' , to `` high scenarios '' of 24.8 billion . One
extreme scenario predicted a massive increase to 256 billion by 2150 , assuming the global fertility rate remained at its 1995 level of 3.04 children per woman
; however , by 2010 the global fertility rate had declined to 2.52 . There is no estimation for the exact day or month the world 's population surpassed one or
two billion . The points at which it reached three and four billion were not officially noted , but the International Database of the United States Census
Bureau placed them in July 1959 and April 1974 respectively . The United Nations did determine , and commemorate , the `` Day of 5 Billion '' on July 11 , 1987
, and the `` Day of 6 Billion '' on October 12 , 1999 . The Population Division of the United Nations declared the `` Day of 7 Billion '' to be October 31 ,
2011 .
</item 16>

<item 17>
World population
127 7,349 8,501 Notes : China = excludes Hong Kong and Macau 2030 = Medium variant Contents ( hide ) 1 Population by region 1.1 Population by continent 2
History 2.1 Antiquity and Middle Ages 2.2 Modern era 2.3 Milestones by the billions 3 Global demographics 4 Largest populations by country 4.1 Most densely
populated countries 5 Fluctuation 5.1 Population growth by region 5.2 Past population 5.3 Projections 6 Mathematical approximations 6.1 Years for world
population to double 7 Overpopulation 7.1 Predictions of scarcity 7.2 Environmental impacts 7.3 Population control 7.4 Overpopulation skepticism 8 See also 9
Notes 10 References 11 External links Population by region ( edit ) Six of the Earth 's seven continents are permanently inhabited on a large scale . Asia is
the most populous continent , with its 4.3 billion inhabitants accounting for 60 % of the world population . The world 's two most populated countries , China
and India , together constitute about 37 % of the world 's population .
</item 17>

<item 18>
World population
Improved material conditions led to the population of Britain increasing from 10 million to 40 million in the 19th century . The population of the United
Kingdom reached 60 million in 2006 . The United States saw its population grow from around 5.3 million in 1800 to 106 million in 1920 , exceeding 307 million in
2010 . The first half of the 20th century in Imperial Russia and the Soviet Union was marked by a succession of major wars , famines and other disasters which
caused large - scale population losses ( approximately 60 million excess deaths ) . After the collapse of the Soviet Union , Russia 's population declined
significantly -- from 150 million in 1991 to 143 million in 2012 -- but by 2013 this decline appeared to have halted . Many countries in the developing world
have experienced extremely rapid population growth since the early 20th century , due to economic development and improvements in public health . China 's
population rose from approximately 430 million in 1850 to 580 million in 1953 , and now stands at over 1.3 billion .
</item 18>

<item 19>
World population
However , after 2024 , it is unlikely that there will be another doubling of the global population in the 21st century . Historic chart showing the periods of
time the world population has taken to double , from 1700 to 2000 Starting at 500 million Population ( in billions ) 0.5 8 Year 1500 1804 1927 2024 Years
elapsed 304 123 47 50 Starting at 375 million Population ( in billions ) 0.375 0.75 1.5 6 Year 1171 1715 1881 1960 1999 Years elapsed 544 166 79 39
Overpopulation ( edit ) Main articles : Human overpopulation and Malthusian catastrophe Predictions of scarcity ( edit ) Greater Los Angeles lies on a coastal
mediterranean savannah with a small watershed that is able to support at most one million people on its own water ; as of 2015 , the area has a population of
over 18 million . Researchers predict that similar cases of resource scarcity will grow more common as the world population increases .
</item 19>

<item 20>
World population
The world population has grown by over four billion since the beginning of the Green Revolution , but food production has so far kept pace with population
growth . Most scholars believe that , without the Revolution , there would be greater levels of famine and malnutrition than the UN presently documents .
However , neo-Malthusians point out that fossil fuels provided the energy for the Green Revolution , in the form of natural gas - derived fertilizers , oil -
derived pesticides , and hydrocarbon - fueled irrigation , and that many crops have become so genetically uniform that a crop failure in any one country could
potentially have global repercussions . In 2004 , a meta - analysis of 70 quantitative studies estimating a sustainable limit to the world population generated
a meta - estimate of 7.7 billion people . Graph of the global human population from 10,000 BC to AD 2000 , from the US Census Bureau . The graph shows the
extremely rapid growth in the world population that has taken place since the 18th century . The human population has been growing rapidly since the mid-1800s .
</item 20>
=== END ITEM id=78877ddd90a2dc03 ===
